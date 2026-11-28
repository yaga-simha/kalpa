//! Four zero-magic ECS MIR optimization passes keeping `queries[q.query_idx]` synchronized.

use std::collections::{HashMap, HashSet};

use super::types::{
    BinOp, BuildProfile, MirConst, MirExpr, MirLValue, MirModule, MirQueryAccess, MirQueryChain,
    MirSink, MirSpawn, MirStmt,
};
use crate::diagnostic::{Diagnostic, Severity};

/// Executes the 4 zero-magic ECS MIR optimization passes under [`BuildProfile::Dev`].
pub fn run_passes(module: &mut MirModule) -> Result<(), Vec<Diagnostic>> {
    run_passes_with_profile(module, BuildProfile::Dev)
}

/// Executes the 4 zero-magic ECS MIR optimization passes under the specified [`BuildProfile`].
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
        let explicit_par = sys.is_par;
        let has_mut_res = sys.params.iter().any(|p| p.mutable);
        let ro_flags: Vec<bool> = sys
            .params
            .iter()
            .map(|p| !p.mutable || res_ro.get(&p.res_name).copied().unwrap_or(false))
            .collect();

        let mut hoist_counter = 0u32;
        pass1_body(
            &mut sys.body,
            &ro_flags,
            profile,
            has_mut_res,
            &mut hoist_counter,
            &mut diags,
        );
        sync_queries(&sys.body, &mut sys.queries);
        pass2_body(&mut sys.body);
        sync_queries(&sys.body, &mut sys.queries);
        pass3_queries(&mut sys.body, &mut sys.queries, &mut diags);
        sync_queries(&sys.body, &mut sys.queries);
        pass4_body(&mut sys.body);
        sync_queries(&sys.body, &mut sys.queries);

        sys.is_par = (explicit_par || sys.queries.iter().any(|q| q.parallel))
            && sys
                .queries
                .iter()
                .all(|q| q.parallel || q.entity_target.is_some());
    }

    for obs in &mut module.observers {
        let has_mut_res = obs.params.iter().any(|p| p.mutable);
        let ro_flags: Vec<bool> = obs
            .params
            .iter()
            .map(|p| !p.mutable || res_ro.get(&p.res_name).copied().unwrap_or(false))
            .collect();
        let mut hoist_counter = 0u32;
        pass1_body(
            &mut obs.body,
            &ro_flags,
            profile,
            has_mut_res,
            &mut hoist_counter,
            &mut diags,
        );
        sync_queries(&obs.body, &mut obs.queries);
        pass2_body(&mut obs.body);
        sync_queries(&obs.body, &mut obs.queries);
        pass3_queries(&mut obs.body, &mut obs.queries, &mut diags);
        sync_queries(&obs.body, &mut obs.queries);
        pass4_body(&mut obs.body);
        sync_queries(&obs.body, &mut obs.queries);
    }

    for hf in &mut module.helper_fns {
        if profile == BuildProfile::Release {
            strip_release_stmts(&mut hf.body);
        }
    }

    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

fn err(code: &'static str, msg: impl Into<String>, label: impl Into<String>) -> Diagnostic {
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

// --- Synchronization helper: keeps `queries[q.query_idx]` identical to embedded `QueryChain`/`QueryExpr` ---

fn sync_queries(stmts: &[MirStmt], queries: &mut [MirQueryChain]) {
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => {
                if let Some(slot) = queries.get_mut(q.query_idx as usize) {
                    *slot = (**q).clone();
                }
                sync_query_nested(q, queries);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                sync_expr(cond, queries);
                sync_queries(then_body, queries);
                sync_queries(else_body, queries);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                sync_expr(scrutinee, queries);
                for (_, b) in arms {
                    sync_queries(b, queries);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                sync_expr(start, queries);
                sync_expr(end, queries);
                sync_queries(body, queries);
            }
            MirStmt::Spawn(sp) => sync_spawn(sp, queries),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                sync_expr(start, queries);
                sync_expr(end, queries);
                sync_spawn(item, queries);
            }
            MirStmt::Insert { entity, comps } => {
                sync_expr(entity, queries);
                for c in comps {
                    for (_, fw) in &c.field_writes {
                        sync_expr(fw, queries);
                    }
                }
            }
            MirStmt::Assign { target, expr, .. } => {
                sync_lvalue(target, queries);
                sync_expr(expr, queries);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                sync_expr(src, queries);
                sync_expr(dst, queries);
            }
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => sync_expr(expr, queries),
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    sync_expr(t, queries);
                }
                sync_expr(payload, queries);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    sync_expr(a, queries);
                }
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn sync_spawn(sp: &MirSpawn, queries: &mut [MirQueryChain]) {
    for c in &sp.comps {
        for (_, fw) in &c.field_writes {
            sync_expr(fw, queries);
        }
    }
    for ch in &sp.children {
        sync_spawn(ch, queries);
    }
}

fn sync_lvalue(lv: &MirLValue, queries: &mut [MirQueryChain]) {
    match lv {
        MirLValue::Field { base, .. } => sync_lvalue(base, queries),
        MirLValue::Index { base, index, .. } => {
            sync_lvalue(base, queries);
            sync_expr(index, queries);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn sync_query_nested(q: &MirQueryChain, queries: &mut [MirQueryChain]) {
    if let Some(ref nt) = q.named_target {
        sync_expr(nt, queries);
    }
    if let Some(ref et) = q.entity_target {
        sync_expr(et, queries);
    }
    if let Some(ref f) = q.filter {
        sync_expr(f, queries);
    }
    match &q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => sync_queries(body, queries),
        MirSink::SpawnBatch { item, .. } => sync_spawn(item, queries),
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                sync_expr(t, queries);
            }
            sync_expr(payload, queries);
        }
        MirSink::SendMsg { payload, .. } => sync_expr(payload, queries),
        MirSink::Reduce { init, expr, .. } => {
            sync_expr(init, queries);
            sync_expr(expr, queries);
        }
        MirSink::Any { expr } => sync_expr(expr, queries),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn sync_expr(expr: &MirExpr, queries: &mut [MirQueryChain]) {
    match expr {
        MirExpr::QueryExpr(q) => {
            if let Some(slot) = queries.get_mut(q.query_idx as usize) {
                *slot = (**q).clone();
            }
            sync_query_nested(q, queries);
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            sync_expr(cond, queries);
            sync_queries(then_body, queries);
            if let Some(v) = then_val {
                sync_expr(v, queries);
            }
            sync_queries(else_body, queries);
            if let Some(v) = else_val {
                sync_expr(v, queries);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            sync_expr(scrutinee, queries);
            for (_, b, v) in arms {
                sync_queries(b, queries);
                if let Some(tv) = v {
                    sync_expr(tv, queries);
                }
            }
        }
        MirExpr::Field { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => sync_expr(base, queries),
        MirExpr::OptionMethod { expr, default, .. } => {
            sync_expr(expr, queries);
            if let Some(d) = default {
                sync_expr(d, queries);
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            sync_expr(lhs, queries);
            sync_expr(rhs, queries);
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                sync_expr(fw, queries);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                sync_expr(e, queries);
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

// --- Pass 1: Chunk-Loop Fusion, Invariant Hoisting, PAR/SEQ, CHUNK_STOP, Release-Strip ---

fn pass1_body(
    stmts: &mut Vec<MirStmt>,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    diags: &mut Vec<Diagnostic>,
) {
    if profile == BuildProfile::Release {
        strip_release_stmts(stmts);
    }
    let mut i = 0;
    while i < stmts.len() {
        let mut pre_hoist = Vec::new();
        match &mut stmts[i] {
            MirStmt::QueryChain(q) => {
                pass1_query(
                    q,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => {
                pass1_expr(
                    expr,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::Assign { target, expr, .. } => {
                pass1_lvalue(
                    target,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_expr(
                    expr,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                pass1_expr(
                    src,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_expr(
                    dst,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    pass1_expr(
                        t,
                        ro_res,
                        profile,
                        has_mut_res,
                        hoist_counter,
                        &mut pre_hoist,
                        diags,
                    );
                }
                pass1_expr(
                    payload,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    pass1_expr(
                        a,
                        ro_res,
                        profile,
                        has_mut_res,
                        hoist_counter,
                        &mut pre_hoist,
                        diags,
                    );
                }
            }
            MirStmt::Spawn(sp) => {
                pass1_spawn(
                    sp,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
            }
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                pass1_expr(
                    start,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_expr(
                    end,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_spawn_scoped(item, ro_res, profile, has_mut_res, hoist_counter, diags);
            }
            MirStmt::Insert { entity, comps } => {
                pass1_expr(
                    entity,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        pass1_expr(
                            fw,
                            ro_res,
                            profile,
                            has_mut_res,
                            hoist_counter,
                            &mut pre_hoist,
                            diags,
                        );
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                pass1_expr(
                    cond,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_body(
                    then_body,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    diags,
                );
                pass1_body(
                    else_body,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    diags,
                );
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                pass1_expr(
                    scrutinee,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                for (_, b) in arms {
                    pass1_body(b, ro_res, profile, has_mut_res, hoist_counter, diags);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                pass1_expr(
                    start,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_expr(
                    end,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    &mut pre_hoist,
                    diags,
                );
                pass1_body(body, ro_res, profile, has_mut_res, hoist_counter, diags);
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
        if !pre_hoist.is_empty() {
            let n = pre_hoist.len();
            stmts.splice(i..i, pre_hoist);
            i += n + 1;
        } else {
            i += 1;
        }
    }
}

fn pass1_lvalue(
    lv: &mut MirLValue,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    pre_hoist: &mut Vec<MirStmt>,
    diags: &mut Vec<Diagnostic>,
) {
    match lv {
        MirLValue::Field { base, .. } => {
            pass1_lvalue(
                base,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
        MirLValue::Index { base, index, .. } => {
            pass1_lvalue(
                base,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            pass1_expr(
                index,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn pass1_spawn(
    sp: &mut MirSpawn,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    pre_hoist: &mut Vec<MirStmt>,
    diags: &mut Vec<Diagnostic>,
) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            pass1_expr(
                fw,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
    }
    for ch in &mut sp.children {
        pass1_spawn(
            ch,
            ro_res,
            profile,
            has_mut_res,
            hoist_counter,
            pre_hoist,
            diags,
        );
    }
}

fn pass1_spawn_scoped(
    sp: &mut MirSpawn,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    diags: &mut Vec<Diagnostic>,
) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            pass1_expr_scoped(fw, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
    }
    for ch in &mut sp.children {
        pass1_spawn_scoped(ch, ro_res, profile, has_mut_res, hoist_counter, diags);
    }
}

fn pass1_expr_scoped(
    expr: &mut MirExpr,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    diags: &mut Vec<Diagnostic>,
) {
    let mut local_hoist = Vec::new();
    pass1_expr(
        expr,
        ro_res,
        profile,
        has_mut_res,
        hoist_counter,
        &mut local_hoist,
        diags,
    );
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

fn pass1_expr(
    expr: &mut MirExpr,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    pre_hoist: &mut Vec<MirStmt>,
    diags: &mut Vec<Diagnostic>,
) {
    match expr {
        MirExpr::QueryExpr(q) => {
            pass1_query(
                q,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            pass1_expr(
                cond,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            pass1_body(
                then_body,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                diags,
            );
            if let Some(v) = then_val {
                pass1_expr(
                    v,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    then_body,
                    diags,
                );
            }
            pass1_body(
                else_body,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                diags,
            );
            if let Some(v) = else_val {
                pass1_expr(
                    v,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    else_body,
                    diags,
                );
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            pass1_expr(
                scrutinee,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            for (_, b, tv) in arms {
                pass1_body(b, ro_res, profile, has_mut_res, hoist_counter, diags);
                if let Some(v) = tv {
                    pass1_expr(v, ro_res, profile, has_mut_res, hoist_counter, b, diags);
                }
            }
        }
        MirExpr::Binary { op, lhs, rhs, .. } => {
            pass1_expr(
                lhs,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            if matches!(op, BinOp::And | BinOp::Or) {
                pass1_expr_scoped(rhs, ro_res, profile, has_mut_res, hoist_counter, diags);
            } else {
                pass1_expr(
                    rhs,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    pre_hoist,
                    diags,
                );
            }
        }
        MirExpr::Index { base, index, .. } => {
            pass1_expr(
                base,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            pass1_expr(
                index,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            pass1_expr(
                base,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            pass1_expr(
                expr,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                pre_hoist,
                diags,
            );
            if let Some(d) = default {
                pass1_expr(
                    d,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    pre_hoist,
                    diags,
                );
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                pass1_expr(
                    fw,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    pre_hoist,
                    diags,
                );
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                pass1_expr(
                    e,
                    ro_res,
                    profile,
                    has_mut_res,
                    hoist_counter,
                    pre_hoist,
                    diags,
                );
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

fn pass1_query(
    q: &mut MirQueryChain,
    ro_res: &[bool],
    profile: BuildProfile,
    has_mut_res: bool,
    hoist_counter: &mut u32,
    hoisted: &mut Vec<MirStmt>,
    diags: &mut Vec<Diagnostic>,
) {
    if profile == BuildProfile::Release {
        q.probe_label = None;
    }

    // Re-index term_idx & col_idx and enforce <= 63 data columns
    let mut t_idx = 0u32;
    let mut c_idx = 0u32;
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
        diags.push(err(
            "E0203",
            format!("query accesses {c_idx} columns (> 63 ABI limit)"),
            "exceeds 63-column limit",
        ));
    }

    if let Some(ref mut nt) = q.named_target {
        pass1_expr(
            nt,
            ro_res,
            profile,
            has_mut_res,
            hoist_counter,
            hoisted,
            diags,
        );
    }
    if let Some(ref mut et) = q.entity_target {
        pass1_expr(
            et,
            ro_res,
            profile,
            has_mut_res,
            hoist_counter,
            hoisted,
            diags,
        );
    }
    if let Some(ref mut f) = q.filter {
        pass1_expr_scoped(f, ro_res, profile, has_mut_res, hoist_counter, diags);
    }

    // Hoist loop-invariant immutable ResRead / Field(ResRead) out of query closures
    if !ro_res.is_empty() {
        let mut map: Vec<(MirExpr, String)> = Vec::new();
        if let Some(ref mut f) = q.filter {
            hoist_res_in_expr(f, ro_res, hoist_counter, hoisted, &mut map);
        }
        match &mut q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                hoist_res_in_stmts(body, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::SpawnBatch { item, .. } => {
                hoist_res_in_spawn(item, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::Trigger {
                payload, target, ..
            } => {
                if let Some(t) = target {
                    hoist_res_in_expr(t, ro_res, hoist_counter, hoisted, &mut map);
                }
                hoist_res_in_expr(payload, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::SendMsg { payload, .. } => {
                hoist_res_in_expr(payload, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::Reduce { init, expr, .. } => {
                hoist_res_in_expr(init, ro_res, hoist_counter, hoisted, &mut map);
                hoist_res_in_expr(expr, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::Any { expr } => {
                hoist_res_in_expr(expr, ro_res, hoist_counter, hoisted, &mut map);
            }
            MirSink::Despawn | MirSink::Count => {}
        }
    }

    // Recurse into sink nested statements/expressions
    match &mut q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => {
            pass1_body(body, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::SpawnBatch { item, .. } => {
            pass1_spawn_scoped(item, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                pass1_expr_scoped(t, ro_res, profile, has_mut_res, hoist_counter, diags);
            }
            pass1_expr_scoped(payload, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::SendMsg { payload, .. } => {
            pass1_expr_scoped(payload, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::Reduce { init, expr, .. } => {
            pass1_expr(
                init,
                ro_res,
                profile,
                has_mut_res,
                hoist_counter,
                hoisted,
                diags,
            );
            pass1_expr_scoped(expr, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::Any { expr } => {
            pass1_expr_scoped(expr, ro_res, profile, has_mut_res, hoist_counter, diags);
        }
        MirSink::Despawn | MirSink::Count => {}
    }

    // Determine parallel eligibility (FOR_EACH_PAR vs FOR_EACH_SEQ)
    q.parallel = !q.is_message
        && q.entity_target.is_none()
        && !has_mut_res
        && q.named_target.as_ref().is_none_or(|e| !expr_has_queries(e))
        && match &q.sink {
            MirSink::Count => q.filter.as_ref().is_none_or(|f| !expr_has_queries(f)),
            MirSink::Any { expr } => {
                !expr_has_queries(expr) && q.filter.as_ref().is_none_or(|f| !expr_has_queries(f))
            }
            MirSink::Update { body, .. } => {
                !body_has_commands_or_mut_res(body)
                    && q.filter.as_ref().is_none_or(|f| !expr_has_queries(f))
            }
            _ => false,
        };
}

fn hoist_res_in_stmts(
    stmts: &mut [MirStmt],
    ro_res: &[bool],
    counter: &mut u32,
    hoisted: &mut Vec<MirStmt>,
    map: &mut Vec<(MirExpr, String)>,
) {
    for s in stmts {
        match s {
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => {
                hoist_res_in_expr(expr, ro_res, counter, hoisted, map);
            }
            MirStmt::Assign { target, expr, .. } => {
                hoist_res_in_lvalue(target, ro_res, counter, hoisted, map);
                hoist_res_in_expr(expr, ro_res, counter, hoisted, map);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                hoist_res_in_expr(src, ro_res, counter, hoisted, map);
                hoist_res_in_expr(dst, ro_res, counter, hoisted, map);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    hoist_res_in_expr(t, ro_res, counter, hoisted, map);
                }
                hoist_res_in_expr(payload, ro_res, counter, hoisted, map);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    hoist_res_in_expr(a, ro_res, counter, hoisted, map);
                }
            }
            MirStmt::Spawn(sp) => hoist_res_in_spawn(sp, ro_res, counter, hoisted, map),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                hoist_res_in_expr(start, ro_res, counter, hoisted, map);
                hoist_res_in_expr(end, ro_res, counter, hoisted, map);
                hoist_res_in_spawn(item, ro_res, counter, hoisted, map);
            }
            MirStmt::Insert { entity, comps } => {
                hoist_res_in_expr(entity, ro_res, counter, hoisted, map);
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        hoist_res_in_expr(fw, ro_res, counter, hoisted, map);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                hoist_res_in_expr(cond, ro_res, counter, hoisted, map);
                hoist_res_in_stmts(then_body, ro_res, counter, hoisted, map);
                hoist_res_in_stmts(else_body, ro_res, counter, hoisted, map);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                hoist_res_in_expr(scrutinee, ro_res, counter, hoisted, map);
                for (_, b) in arms {
                    hoist_res_in_stmts(b, ro_res, counter, hoisted, map);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                hoist_res_in_expr(start, ro_res, counter, hoisted, map);
                hoist_res_in_expr(end, ro_res, counter, hoisted, map);
                hoist_res_in_stmts(body, ro_res, counter, hoisted, map);
            }
            MirStmt::QueryChain(_)
            | MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn hoist_res_in_lvalue(
    lv: &mut MirLValue,
    ro_res: &[bool],
    counter: &mut u32,
    hoisted: &mut Vec<MirStmt>,
    map: &mut Vec<(MirExpr, String)>,
) {
    match lv {
        MirLValue::Field { base, .. } => hoist_res_in_lvalue(base, ro_res, counter, hoisted, map),
        MirLValue::Index { base, index, .. } => {
            hoist_res_in_lvalue(base, ro_res, counter, hoisted, map);
            hoist_res_in_expr(index, ro_res, counter, hoisted, map);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn hoist_res_in_spawn(
    sp: &mut MirSpawn,
    ro_res: &[bool],
    counter: &mut u32,
    hoisted: &mut Vec<MirStmt>,
    map: &mut Vec<(MirExpr, String)>,
) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            hoist_res_in_expr(fw, ro_res, counter, hoisted, map);
        }
    }
    for ch in &mut sp.children {
        hoist_res_in_spawn(ch, ro_res, counter, hoisted, map);
    }
}

fn hoist_res_in_expr(
    expr: &mut MirExpr,
    ro_res: &[bool],
    counter: &mut u32,
    hoisted: &mut Vec<MirStmt>,
    map: &mut Vec<(MirExpr, String)>,
) {
    let is_ro_res_field = match expr {
        MirExpr::Field { base, .. } => {
            matches!(base.as_ref(), MirExpr::ResRead { res_idx, .. } if ro_res.get(*res_idx as usize).copied().unwrap_or(false))
        }
        MirExpr::ResRead { res_idx, .. } => ro_res.get(*res_idx as usize).copied().unwrap_or(false),
        _ => false,
    };
    if is_ro_res_field && expr.ty().size() <= 16 {
        let name = if let Some((_, existing)) = map.iter().find(|(e, _)| e == expr) {
            existing.clone()
        } else {
            *counter += 1;
            let n = format!("__kratu_hoist_{counter}");
            hoisted.push(MirStmt::Let {
                name: n.clone(),
                ty: expr.ty(),
                mutable: false,
                expr: expr.clone(),
            });
            map.push((expr.clone(), n.clone()));
            n
        };
        *expr = MirExpr::Local {
            name,
            ty: expr.ty(),
        };
        return;
    }
    match expr {
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            hoist_res_in_expr(lhs, ro_res, counter, hoisted, map);
            hoist_res_in_expr(rhs, ro_res, counter, hoisted, map);
        }
        MirExpr::Unary { expr: e, .. }
        | MirExpr::Cast { expr: e, .. }
        | MirExpr::Field { base: e, .. }
        | MirExpr::Swizzle { base: e, .. }
        | MirExpr::OptionSome { expr: e, .. }
        | MirExpr::InlineStrMethod { expr: e, .. }
        | MirExpr::GlobalTransformMethod { expr: e, .. } => {
            hoist_res_in_expr(e, ro_res, counter, hoisted, map);
        }
        MirExpr::OptionMethod {
            expr: e, default, ..
        } => {
            hoist_res_in_expr(e, ro_res, counter, hoisted, map);
            if let Some(d) = default {
                hoist_res_in_expr(d, ro_res, counter, hoisted, map);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                hoist_res_in_expr(fw, ro_res, counter, hoisted, map);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                hoist_res_in_expr(e, ro_res, counter, hoisted, map);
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
            hoist_res_in_expr(cond, ro_res, counter, hoisted, map);
            hoist_res_in_stmts(then_body, ro_res, counter, hoisted, map);
            if let Some(v) = then_val {
                hoist_res_in_expr(v, ro_res, counter, hoisted, map);
            }
            hoist_res_in_stmts(else_body, ro_res, counter, hoisted, map);
            if let Some(v) = else_val {
                hoist_res_in_expr(v, ro_res, counter, hoisted, map);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            hoist_res_in_expr(scrutinee, ro_res, counter, hoisted, map);
            for (_, b, tv) in arms {
                hoist_res_in_stmts(b, ro_res, counter, hoisted, map);
                if let Some(v) = tv {
                    hoist_res_in_expr(v, ro_res, counter, hoisted, map);
                }
            }
        }
        _ => {}
    }
}

fn body_has_commands_or_mut_res(stmts: &[MirStmt]) -> bool {
    stmts.iter().any(|s| match s {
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
        | MirStmt::QueryChain(_) => true,
        MirStmt::Assign { target, expr, .. } => {
            lvalue_touches_res(target) || expr_has_queries(expr)
        }
        MirStmt::Let { expr, .. }
        | MirStmt::Return(Some(expr))
        | MirStmt::Assert { cond: expr, .. } => expr_has_queries(expr),
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_has_queries(cond)
                || body_has_commands_or_mut_res(then_body)
                || body_has_commands_or_mut_res(else_body)
        }
        MirStmt::Match {
            scrutinee, arms, ..
        } => {
            expr_has_queries(scrutinee) || arms.iter().any(|(_, b)| body_has_commands_or_mut_res(b))
        }
        MirStmt::ForRange {
            start, end, body, ..
        } => expr_has_queries(start) || expr_has_queries(end) || body_has_commands_or_mut_res(body),
        MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
            args.iter().any(expr_has_queries)
        }
        MirStmt::Break | MirStmt::Continue | MirStmt::Return(None) => false,
    })
}

fn lvalue_touches_res(lv: &MirLValue) -> bool {
    match lv {
        MirLValue::Res { .. } => true,
        MirLValue::Field { base, .. } => lvalue_touches_res(base),
        MirLValue::Index { base, index, .. } => lvalue_touches_res(base) || expr_has_queries(index),
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } => false,
    }
}

fn expr_has_queries(expr: &MirExpr) -> bool {
    match expr {
        MirExpr::QueryExpr(_) => true,
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            expr_has_queries(cond)
                || body_has_commands_or_mut_res(then_body)
                || then_val.as_deref().is_some_and(expr_has_queries)
                || body_has_commands_or_mut_res(else_body)
                || else_val.as_deref().is_some_and(expr_has_queries)
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            expr_has_queries(scrutinee)
                || arms.iter().any(|(_, b, tv)| {
                    body_has_commands_or_mut_res(b) || tv.as_deref().is_some_and(expr_has_queries)
                })
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => expr_has_queries(lhs) || expr_has_queries(rhs),
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => expr_has_queries(base),
        MirExpr::OptionMethod { expr, default, .. } => {
            expr_has_queries(expr) || default.as_deref().is_some_and(expr_has_queries)
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            field_writes.iter().any(|(_, fw)| expr_has_queries(fw))
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => elems.iter().any(expr_has_queries),
        _ => false,
    }
}

fn strip_release_stmts(stmts: &mut Vec<MirStmt>) {
    stmts.retain(|s| !matches!(s, MirStmt::DebugGizmo { .. }));
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => strip_release_query(q),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                strip_release_expr(cond);
                strip_release_stmts(then_body);
                strip_release_stmts(else_body);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                strip_release_expr(scrutinee);
                for (_, b) in arms {
                    strip_release_stmts(b);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                strip_release_expr(start);
                strip_release_expr(end);
                strip_release_stmts(body);
            }
            MirStmt::Spawn(sp) => strip_release_spawn(sp),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                strip_release_expr(start);
                strip_release_expr(end);
                strip_release_spawn(item);
            }
            MirStmt::Insert { entity, comps } => {
                strip_release_expr(entity);
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        strip_release_expr(fw);
                    }
                }
            }
            MirStmt::Assign { target, expr, .. } => {
                if let MirLValue::Index { index, .. } = target {
                    strip_release_expr(index);
                }
                strip_release_expr(expr);
            }
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => strip_release_expr(expr),
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                strip_release_expr(src);
                strip_release_expr(dst);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    strip_release_expr(t);
                }
                strip_release_expr(payload);
            }
            MirStmt::Log { args, .. } => {
                for a in args {
                    strip_release_expr(a);
                }
            }
            _ => {}
        }
    }
}

fn strip_release_query(q: &mut MirQueryChain) {
    q.probe_label = None;
    if let Some(ref mut nt) = q.named_target {
        strip_release_expr(nt);
    }
    if let Some(ref mut et) = q.entity_target {
        strip_release_expr(et);
    }
    if let Some(ref mut f) = q.filter {
        strip_release_expr(f);
    }
    match &mut q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => strip_release_stmts(body),
        MirSink::SpawnBatch { item, .. } => strip_release_spawn(item),
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                strip_release_expr(t);
            }
            strip_release_expr(payload);
        }
        MirSink::SendMsg { payload, .. } => strip_release_expr(payload),
        MirSink::Reduce { init, expr, .. } => {
            strip_release_expr(init);
            strip_release_expr(expr);
        }
        MirSink::Any { expr } => strip_release_expr(expr),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn strip_release_spawn(sp: &mut MirSpawn) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            strip_release_expr(fw);
        }
    }
    for ch in &mut sp.children {
        strip_release_spawn(ch);
    }
}

fn strip_release_expr(expr: &mut MirExpr) {
    match expr {
        MirExpr::QueryExpr(q) => strip_release_query(q),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            strip_release_expr(cond);
            strip_release_stmts(then_body);
            if let Some(v) = then_val {
                strip_release_expr(v);
            }
            strip_release_stmts(else_body);
            if let Some(v) = else_val {
                strip_release_expr(v);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            strip_release_expr(scrutinee);
            for (_, b, tv) in arms {
                strip_release_stmts(b);
                if let Some(v) = tv {
                    strip_release_expr(v);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            strip_release_expr(lhs);
            strip_release_expr(rhs);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => strip_release_expr(base),
        MirExpr::OptionMethod { expr, default, .. } => {
            strip_release_expr(expr);
            if let Some(d) = default {
                strip_release_expr(d);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                strip_release_expr(fw);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                strip_release_expr(e);
            }
        }
        _ => {}
    }
}

// --- Pass 2: Selective Changed<T> & Lazy entity_get(is_mut = 1) ---

fn pass2_body(stmts: &mut [MirStmt]) {
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => pass2_query(q),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => pass2_expr(expr),
            MirStmt::Assign { target, expr, .. } => {
                pass2_lvalue(target);
                pass2_expr(expr);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                pass2_expr(src);
                pass2_expr(dst);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    pass2_expr(t);
                }
                pass2_expr(payload);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    pass2_expr(a);
                }
            }
            MirStmt::Spawn(sp) => pass2_spawn(sp),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                pass2_expr(start);
                pass2_expr(end);
                pass2_spawn(item);
            }
            MirStmt::Insert { entity, comps } => {
                pass2_expr(entity);
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        pass2_expr(fw);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                pass2_expr(cond);
                pass2_body(then_body);
                pass2_body(else_body);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                pass2_expr(scrutinee);
                for (_, b) in arms {
                    pass2_body(b);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                pass2_expr(start);
                pass2_expr(end);
                pass2_body(body);
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn pass2_lvalue(lv: &mut MirLValue) {
    match lv {
        MirLValue::Field { base, .. } => pass2_lvalue(base),
        MirLValue::Index { base, index, .. } => {
            pass2_lvalue(base);
            pass2_expr(index);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn pass2_spawn(sp: &mut MirSpawn) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            pass2_expr(fw);
        }
    }
    for ch in &mut sp.children {
        pass2_spawn(ch);
    }
}

fn pass2_expr(expr: &mut MirExpr) {
    match expr {
        MirExpr::QueryExpr(q) => pass2_query(q),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            pass2_expr(cond);
            pass2_body(then_body);
            if let Some(v) = then_val {
                pass2_expr(v);
            }
            pass2_body(else_body);
            if let Some(v) = else_val {
                pass2_expr(v);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            pass2_expr(scrutinee);
            for (_, b, tv) in arms {
                pass2_body(b);
                if let Some(v) = tv {
                    pass2_expr(v);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            pass2_expr(lhs);
            pass2_expr(rhs);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => pass2_expr(base),
        MirExpr::OptionMethod { expr, default, .. } => {
            pass2_expr(expr);
            if let Some(d) = default {
                pass2_expr(d);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                pass2_expr(fw);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                pass2_expr(e);
            }
        }
        _ => {}
    }
}

fn pass2_query(q: &mut MirQueryChain) {
    let qidx = q.query_idx;
    if let Some(ref mut nt) = q.named_target {
        pass2_expr(nt);
    }
    if let Some(ref mut et) = q.entity_target {
        pass2_expr(et);
    }
    if let Some(ref mut f) = q.filter {
        pass2_expr(f);
    }
    match &mut q.sink {
        MirSink::Update {
            body,
            selective_dirty_cols,
        } => {
            let mut dirty = HashSet::new();
            collect_written_cols(body, qidx, &mut dirty);
            let mut sorted: Vec<u32> = dirty.into_iter().collect();
            sorted.sort_unstable();
            *selective_dirty_cols = sorted.clone();

            if q.entity_target.is_some() {
                for term in &mut q.terms {
                    term.lazy_mut = matches!(
                        term.access,
                        MirQueryAccess::Write | MirQueryAccess::OptWrite
                    ) && term.col_idx.is_some_and(|c| sorted.contains(&c));
                }
            }
            pass2_body(body);
        }
        MirSink::ForEach { body } => pass2_body(body),
        MirSink::SpawnBatch { item, .. } => pass2_spawn(item),
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                pass2_expr(t);
            }
            pass2_expr(payload);
        }
        MirSink::SendMsg { payload, .. } => pass2_expr(payload),
        MirSink::Reduce { init, expr, .. } => {
            pass2_expr(init);
            pass2_expr(expr);
        }
        MirSink::Any { expr } => pass2_expr(expr),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn collect_written_cols(stmts: &[MirStmt], qidx: u32, out: &mut HashSet<u32>) {
    for s in stmts {
        match s {
            MirStmt::Assign { target, expr, .. } => {
                collect_lvalue_cols(target, qidx, out);
                collect_written_cols_expr(expr, qidx, out);
            }
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => {
                collect_written_cols_expr(expr, qidx, out);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                collect_written_cols_expr(src, qidx, out);
                collect_written_cols_expr(dst, qidx, out);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    collect_written_cols_expr(t, qidx, out);
                }
                collect_written_cols_expr(payload, qidx, out);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    collect_written_cols_expr(a, qidx, out);
                }
            }
            MirStmt::Spawn(sp) => collect_written_cols_spawn(sp, qidx, out),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                collect_written_cols_expr(start, qidx, out);
                collect_written_cols_expr(end, qidx, out);
                collect_written_cols_spawn(item, qidx, out);
            }
            MirStmt::Insert { entity, comps } => {
                collect_written_cols_expr(entity, qidx, out);
                for c in comps {
                    for (_, fw) in &c.field_writes {
                        collect_written_cols_expr(fw, qidx, out);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_written_cols_expr(cond, qidx, out);
                collect_written_cols(then_body, qidx, out);
                collect_written_cols(else_body, qidx, out);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                collect_written_cols_expr(scrutinee, qidx, out);
                for (_, b) in arms {
                    collect_written_cols(b, qidx, out);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                collect_written_cols_expr(start, qidx, out);
                collect_written_cols_expr(end, qidx, out);
                collect_written_cols(body, qidx, out);
            }
            MirStmt::QueryChain(_)
            | MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn collect_written_cols_spawn(sp: &MirSpawn, qidx: u32, out: &mut HashSet<u32>) {
    for c in &sp.comps {
        for (_, fw) in &c.field_writes {
            collect_written_cols_expr(fw, qidx, out);
        }
    }
    for ch in &sp.children {
        collect_written_cols_spawn(ch, qidx, out);
    }
}

fn collect_written_cols_expr(expr: &MirExpr, qidx: u32, out: &mut HashSet<u32>) {
    match expr {
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            collect_written_cols_expr(cond, qidx, out);
            collect_written_cols(then_body, qidx, out);
            if let Some(v) = then_val {
                collect_written_cols_expr(v, qidx, out);
            }
            collect_written_cols(else_body, qidx, out);
            if let Some(v) = else_val {
                collect_written_cols_expr(v, qidx, out);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            collect_written_cols_expr(scrutinee, qidx, out);
            for (_, b, tv) in arms {
                collect_written_cols(b, qidx, out);
                if let Some(v) = tv {
                    collect_written_cols_expr(v, qidx, out);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            collect_written_cols_expr(lhs, qidx, out);
            collect_written_cols_expr(rhs, qidx, out);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            collect_written_cols_expr(base, qidx, out);
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            collect_written_cols_expr(expr, qidx, out);
            if let Some(d) = default {
                collect_written_cols_expr(d, qidx, out);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                collect_written_cols_expr(fw, qidx, out);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                collect_written_cols_expr(e, qidx, out);
            }
        }
        _ => {}
    }
}

fn collect_lvalue_cols(lv: &MirLValue, qidx: u32, out: &mut HashSet<u32>) {
    match lv {
        MirLValue::QueryCol {
            query_idx, col_idx, ..
        } if *query_idx == qidx => {
            out.insert(*col_idx);
        }
        MirLValue::Field { base, .. } => {
            collect_lvalue_cols(base, qidx, out);
        }
        MirLValue::Index { base, index, .. } => {
            collect_lvalue_cols(base, qidx, out);
            collect_written_cols_expr(index, qidx, out);
        }
        _ => {}
    }
}

// --- Pass 3: FilteredAccessSet / ParamSet Inference & Nested Disjointness + ?&T Hoisting ---

fn pass3_queries(
    stmts: &mut [MirStmt],
    queries: &mut [MirQueryChain],
    diags: &mut Vec<Diagnostic>,
) {
    let mut top_indices = Vec::new();
    for (i, q) in queries.iter().enumerate() {
        if !q.is_message && q.entity_target.is_none() {
            top_indices.push(i);
        }
    }
    let mut param_set_ids = HashSet::new();
    for a in 0..top_indices.len() {
        for b in (a + 1)..top_indices.len() {
            let qa = &queries[top_indices[a]];
            let qb = &queries[top_indices[b]];
            if queries_overlap(qa, qb) {
                param_set_ids.insert(qa.query_idx);
                param_set_ids.insert(qb.query_idx);
            }
        }
    }
    if !param_set_ids.is_empty() {
        apply_param_set(stmts, &param_set_ids);
    }
    // Check nested `.entity(id)` disjointness
    check_nested_disjointness(stmts, &HashSet::new(), diags);
}

fn queries_overlap(a: &MirQueryChain, b: &MirQueryChain) -> bool {
    let a_with: HashSet<&str> = a
        .terms
        .iter()
        .filter(|t| {
            matches!(
                t.access,
                MirQueryAccess::With | MirQueryAccess::Read | MirQueryAccess::Write
            )
        })
        .map(|t| t.comp_name.as_str())
        .collect();
    let b_with: HashSet<&str> = b
        .terms
        .iter()
        .filter(|t| {
            matches!(
                t.access,
                MirQueryAccess::With | MirQueryAccess::Read | MirQueryAccess::Write
            )
        })
        .map(|t| t.comp_name.as_str())
        .collect();
    let a_without: HashSet<&str> = a
        .terms
        .iter()
        .filter(|t| t.access == MirQueryAccess::Without)
        .map(|t| t.comp_name.as_str())
        .collect();
    let b_without: HashSet<&str> = b
        .terms
        .iter()
        .filter(|t| t.access == MirQueryAccess::Without)
        .map(|t| t.comp_name.as_str())
        .collect();

    if a_with.intersection(&b_without).next().is_some()
        || b_with.intersection(&a_without).next().is_some()
    {
        return false;
    }

    for ta in &a.terms {
        for tb in &b.terms {
            if ta.comp_name == tb.comp_name
                && ta.access != MirQueryAccess::Entity
                && tb.access != MirQueryAccess::Entity
            {
                let a_mut = matches!(ta.access, MirQueryAccess::Write | MirQueryAccess::OptWrite);
                let b_mut = matches!(tb.access, MirQueryAccess::Write | MirQueryAccess::OptWrite);
                if a_mut || b_mut {
                    return true;
                }
            }
        }
    }
    false
}

fn apply_param_set(stmts: &mut [MirStmt], ids: &HashSet<u32>) {
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => apply_param_set_query(q, ids),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => apply_param_set_expr(expr, ids),
            MirStmt::Assign { target, expr, .. } => {
                apply_param_set_lvalue(target, ids);
                apply_param_set_expr(expr, ids);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                apply_param_set_expr(src, ids);
                apply_param_set_expr(dst, ids);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    apply_param_set_expr(t, ids);
                }
                apply_param_set_expr(payload, ids);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    apply_param_set_expr(a, ids);
                }
            }
            MirStmt::Spawn(sp) => apply_param_set_spawn(sp, ids),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                apply_param_set_expr(start, ids);
                apply_param_set_expr(end, ids);
                apply_param_set_spawn(item, ids);
            }
            MirStmt::Insert { entity, comps } => {
                apply_param_set_expr(entity, ids);
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        apply_param_set_expr(fw, ids);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                apply_param_set_expr(cond, ids);
                apply_param_set(then_body, ids);
                apply_param_set(else_body, ids);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                apply_param_set_expr(scrutinee, ids);
                for (_, b) in arms {
                    apply_param_set(b, ids);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                apply_param_set_expr(start, ids);
                apply_param_set_expr(end, ids);
                apply_param_set(body, ids);
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn apply_param_set_lvalue(lv: &mut MirLValue, ids: &HashSet<u32>) {
    match lv {
        MirLValue::Field { base, .. } => apply_param_set_lvalue(base, ids),
        MirLValue::Index { base, index, .. } => {
            apply_param_set_lvalue(base, ids);
            apply_param_set_expr(index, ids);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn apply_param_set_spawn(sp: &mut MirSpawn, ids: &HashSet<u32>) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            apply_param_set_expr(fw, ids);
        }
    }
    for ch in &mut sp.children {
        apply_param_set_spawn(ch, ids);
    }
}

fn apply_param_set_query(q: &mut MirQueryChain, ids: &HashSet<u32>) {
    if ids.contains(&q.query_idx) {
        q.needs_param_set = true;
        q.parallel = false;
    }
    if let Some(ref mut nt) = q.named_target {
        apply_param_set_expr(nt, ids);
    }
    if let Some(ref mut et) = q.entity_target {
        apply_param_set_expr(et, ids);
    }
    if let Some(ref mut f) = q.filter {
        apply_param_set_expr(f, ids);
    }
    match &mut q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => apply_param_set(body, ids),
        MirSink::SpawnBatch { item, .. } => apply_param_set_spawn(item, ids),
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                apply_param_set_expr(t, ids);
            }
            apply_param_set_expr(payload, ids);
        }
        MirSink::SendMsg { payload, .. } => apply_param_set_expr(payload, ids),
        MirSink::Reduce { init, expr, .. } => {
            apply_param_set_expr(init, ids);
            apply_param_set_expr(expr, ids);
        }
        MirSink::Any { expr } => apply_param_set_expr(expr, ids),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn apply_param_set_expr(expr: &mut MirExpr, ids: &HashSet<u32>) {
    match expr {
        MirExpr::QueryExpr(q) => apply_param_set_query(q, ids),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            apply_param_set_expr(cond, ids);
            apply_param_set(then_body, ids);
            if let Some(v) = then_val {
                apply_param_set_expr(v, ids);
            }
            apply_param_set(else_body, ids);
            if let Some(v) = else_val {
                apply_param_set_expr(v, ids);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            apply_param_set_expr(scrutinee, ids);
            for (_, b, tv) in arms {
                apply_param_set(b, ids);
                if let Some(v) = tv {
                    apply_param_set_expr(v, ids);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            apply_param_set_expr(lhs, ids);
            apply_param_set_expr(rhs, ids);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => apply_param_set_expr(base, ids),
        MirExpr::OptionMethod { expr, default, .. } => {
            apply_param_set_expr(expr, ids);
            if let Some(d) = default {
                apply_param_set_expr(d, ids);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                apply_param_set_expr(fw, ids);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                apply_param_set_expr(e, ids);
            }
        }
        _ => {}
    }
}

fn check_nested_disjointness(
    stmts: &[MirStmt],
    outer_muts: &HashSet<String>,
    diags: &mut Vec<Diagnostic>,
) {
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => check_nested_disjointness_query(q, outer_muts, diags),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => {
                check_nested_disjointness_expr(expr, outer_muts, diags);
            }
            MirStmt::Assign { target, expr, .. } => {
                check_nested_disjointness_lvalue(target, outer_muts, diags);
                check_nested_disjointness_expr(expr, outer_muts, diags);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                check_nested_disjointness_expr(src, outer_muts, diags);
                check_nested_disjointness_expr(dst, outer_muts, diags);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    check_nested_disjointness_expr(t, outer_muts, diags);
                }
                check_nested_disjointness_expr(payload, outer_muts, diags);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    check_nested_disjointness_expr(a, outer_muts, diags);
                }
            }
            MirStmt::Spawn(sp) => check_nested_disjointness_spawn(sp, outer_muts, diags),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                check_nested_disjointness_expr(start, outer_muts, diags);
                check_nested_disjointness_expr(end, outer_muts, diags);
                check_nested_disjointness_spawn(item, outer_muts, diags);
            }
            MirStmt::Insert { entity, comps } => {
                check_nested_disjointness_expr(entity, outer_muts, diags);
                for c in comps {
                    for (_, fw) in &c.field_writes {
                        check_nested_disjointness_expr(fw, outer_muts, diags);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                check_nested_disjointness_expr(cond, outer_muts, diags);
                check_nested_disjointness(then_body, outer_muts, diags);
                check_nested_disjointness(else_body, outer_muts, diags);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                check_nested_disjointness_expr(scrutinee, outer_muts, diags);
                for (_, b) in arms {
                    check_nested_disjointness(b, outer_muts, diags);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                check_nested_disjointness_expr(start, outer_muts, diags);
                check_nested_disjointness_expr(end, outer_muts, diags);
                check_nested_disjointness(body, outer_muts, diags);
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn check_nested_disjointness_lvalue(
    lv: &MirLValue,
    outer_muts: &HashSet<String>,
    diags: &mut Vec<Diagnostic>,
) {
    match lv {
        MirLValue::Field { base, .. } => check_nested_disjointness_lvalue(base, outer_muts, diags),
        MirLValue::Index { base, index, .. } => {
            check_nested_disjointness_lvalue(base, outer_muts, diags);
            check_nested_disjointness_expr(index, outer_muts, diags);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn check_nested_disjointness_spawn(
    sp: &MirSpawn,
    outer_muts: &HashSet<String>,
    diags: &mut Vec<Diagnostic>,
) {
    for c in &sp.comps {
        for (_, fw) in &c.field_writes {
            check_nested_disjointness_expr(fw, outer_muts, diags);
        }
    }
    for ch in &sp.children {
        check_nested_disjointness_spawn(ch, outer_muts, diags);
    }
}

fn check_nested_disjointness_query(
    q: &MirQueryChain,
    outer_muts: &HashSet<String>,
    diags: &mut Vec<Diagnostic>,
) {
    if let Some(ref nt) = q.named_target {
        check_nested_disjointness_expr(nt, outer_muts, diags);
    }
    if let Some(ref et) = q.entity_target {
        check_nested_disjointness_expr(et, outer_muts, diags);
    }
    if !outer_muts.is_empty() {
        for t in &q.terms {
            if t.access != MirQueryAccess::Entity
                && (matches!(t.access, MirQueryAccess::Write | MirQueryAccess::OptWrite)
                    || outer_muts.contains(&t.comp_name))
            {
                diags.push(err(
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
    let mut next_muts = outer_muts.clone();
    for t in &q.terms {
        if matches!(t.access, MirQueryAccess::Write | MirQueryAccess::OptWrite) {
            next_muts.insert(t.comp_name.clone());
        }
    }
    if let Some(ref f) = q.filter {
        check_nested_disjointness_expr(f, &next_muts, diags);
    }
    match &q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => {
            check_nested_disjointness(body, &next_muts, diags);
        }
        MirSink::SpawnBatch { item, .. } => {
            check_nested_disjointness_spawn(item, &next_muts, diags);
        }
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                check_nested_disjointness_expr(t, &next_muts, diags);
            }
            check_nested_disjointness_expr(payload, &next_muts, diags);
        }
        MirSink::SendMsg { payload, .. } => {
            check_nested_disjointness_expr(payload, &next_muts, diags);
        }
        MirSink::Reduce { init, expr, .. } => {
            check_nested_disjointness_expr(init, outer_muts, diags);
            check_nested_disjointness_expr(expr, &next_muts, diags);
        }
        MirSink::Any { expr } => check_nested_disjointness_expr(expr, &next_muts, diags),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn check_nested_disjointness_expr(
    expr: &MirExpr,
    outer_muts: &HashSet<String>,
    diags: &mut Vec<Diagnostic>,
) {
    match expr {
        MirExpr::QueryExpr(q) => check_nested_disjointness_query(q, outer_muts, diags),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            check_nested_disjointness_expr(cond, outer_muts, diags);
            check_nested_disjointness(then_body, outer_muts, diags);
            if let Some(v) = then_val {
                check_nested_disjointness_expr(v, outer_muts, diags);
            }
            check_nested_disjointness(else_body, outer_muts, diags);
            if let Some(v) = else_val {
                check_nested_disjointness_expr(v, outer_muts, diags);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            check_nested_disjointness_expr(scrutinee, outer_muts, diags);
            for (_, b, tv) in arms {
                check_nested_disjointness(b, outer_muts, diags);
                if let Some(v) = tv {
                    check_nested_disjointness_expr(v, outer_muts, diags);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            check_nested_disjointness_expr(lhs, outer_muts, diags);
            check_nested_disjointness_expr(rhs, outer_muts, diags);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            check_nested_disjointness_expr(base, outer_muts, diags);
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            check_nested_disjointness_expr(expr, outer_muts, diags);
            if let Some(d) = default {
                check_nested_disjointness_expr(d, outer_muts, diags);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                check_nested_disjointness_expr(fw, outer_muts, diags);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                check_nested_disjointness_expr(e, outer_muts, diags);
            }
        }
        _ => {}
    }
}

// --- Pass 4: SpawnBatch Coalescing & 1-Based TempSlot Assignment ---

fn pass4_body(stmts: &mut [MirStmt]) {
    let mut slot = 1u32;
    pass4_stmts(stmts, &mut slot);
}

fn pass4_stmts(stmts: &mut [MirStmt], slot: &mut u32) {
    for s in stmts {
        match s {
            MirStmt::Spawn(sp) => {
                pass4_spawn_exprs(sp, slot);
                assign_temp_slots(sp, slot);
            }
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                pass4_expr(start, slot);
                pass4_expr(end, slot);
                pass4_spawn_exprs(item, slot);
                assign_temp_slots(item, slot);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                pass4_expr(start, slot);
                pass4_expr(end, slot);
                pass4_stmts(body, slot);
                if body.len() == 1
                    && let MirStmt::Spawn(item) = &body[0]
                    && item.children.is_empty()
                {
                    *s = MirStmt::SpawnBatch {
                        var: var.clone(),
                        start: start.clone(),
                        end: end.clone(),
                        inclusive: *inclusive,
                        item: item.clone(),
                    };
                }
            }
            MirStmt::QueryChain(q) => pass4_query(q, slot),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => pass4_expr(expr, slot),
            MirStmt::Assign { target, expr, .. } => {
                pass4_lvalue(target, slot);
                pass4_expr(expr, slot);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                pass4_expr(src, slot);
                pass4_expr(dst, slot);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    pass4_expr(t, slot);
                }
                pass4_expr(payload, slot);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    pass4_expr(a, slot);
                }
            }
            MirStmt::Insert { entity, comps } => {
                pass4_expr(entity, slot);
                for c in comps {
                    for (_, fw) in &mut c.field_writes {
                        pass4_expr(fw, slot);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                pass4_expr(cond, slot);
                pass4_stmts(then_body, slot);
                pass4_stmts(else_body, slot);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                pass4_expr(scrutinee, slot);
                for (_, b) in arms {
                    pass4_stmts(b, slot);
                }
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn pass4_spawn_exprs(sp: &mut MirSpawn, slot: &mut u32) {
    for c in &mut sp.comps {
        for (_, fw) in &mut c.field_writes {
            pass4_expr(fw, slot);
        }
    }
    for ch in &mut sp.children {
        pass4_spawn_exprs(ch, slot);
    }
}

fn pass4_lvalue(lv: &mut MirLValue, slot: &mut u32) {
    match lv {
        MirLValue::Field { base, .. } => pass4_lvalue(base, slot),
        MirLValue::Index { base, index, .. } => {
            pass4_lvalue(base, slot);
            pass4_expr(index, slot);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn pass4_query(q: &mut MirQueryChain, slot: &mut u32) {
    if let Some(ref mut nt) = q.named_target {
        pass4_expr(nt, slot);
    }
    if let Some(ref mut et) = q.entity_target {
        pass4_expr(et, slot);
    }
    if let Some(ref mut f) = q.filter {
        pass4_expr(f, slot);
    }
    match &mut q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => pass4_stmts(body, slot),
        MirSink::SpawnBatch { item, .. } => {
            pass4_spawn_exprs(item, slot);
            assign_temp_slots(item, slot);
        }
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                pass4_expr(t, slot);
            }
            pass4_expr(payload, slot);
        }
        MirSink::SendMsg { payload, .. } => pass4_expr(payload, slot),
        MirSink::Reduce { init, expr, .. } => {
            pass4_expr(init, slot);
            pass4_expr(expr, slot);
        }
        MirSink::Any { expr } => pass4_expr(expr, slot),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn pass4_expr(expr: &mut MirExpr, slot: &mut u32) {
    match expr {
        MirExpr::QueryExpr(q) => pass4_query(q, slot),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            pass4_expr(cond, slot);
            pass4_stmts(then_body, slot);
            if let Some(v) = then_val {
                pass4_expr(v, slot);
            }
            pass4_stmts(else_body, slot);
            if let Some(v) = else_val {
                pass4_expr(v, slot);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            pass4_expr(scrutinee, slot);
            for (_, b, tv) in arms {
                pass4_stmts(b, slot);
                if let Some(v) = tv {
                    pass4_expr(v, slot);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            pass4_expr(lhs, slot);
            pass4_expr(rhs, slot);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => pass4_expr(base, slot),
        MirExpr::OptionMethod { expr, default, .. } => {
            pass4_expr(expr, slot);
            if let Some(d) = default {
                pass4_expr(d, slot);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, fw) in field_writes {
                pass4_expr(fw, slot);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                pass4_expr(e, slot);
            }
        }
        _ => {}
    }
}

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
