//! Static ABI descriptor emission, handle table planning, and `__kalpa_rt` layout.

use std::collections::{BTreeMap, HashMap};

use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use kalpa_abi::{
    ABI_VERSION, COL_FLAG_OPTIONAL, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED,
    COL_FLAG_WRITE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RELATION, COMP_FLAG_RESOURCE, LOCAL_COMP_HANDLE_BIT, OBS_FLAG_ON_ADD,
    OBS_FLAG_ON_REMOVE, QUERY_KIND_ECS, QUERY_KIND_MESSAGE, RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT,
    RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_RES, RESOLVE_KIND_STATE, SYS_FLAG_ONCE_POST,
    SYS_FLAG_ONCE_PRE, SYS_FLAG_PARALLEL, TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TERM_FILTER_WITH,
    TERM_FILTER_WITHOUT,
};

use super::types::KratuError;
use crate::mir::{
    MirExpr, MirField, MirLValue, MirModule, MirObserverKind, MirOncePhase, MirQueryAccess,
    MirQueryChain, MirSink, MirSpawn, MirStmt, align_up,
};

/// Byte offset of `host_ctx` in `__kalpa_rt` (after 13 × 8 B ABI slot function pointers).
pub(crate) const RT_HOST_CTX_OFFSET: i32 = 104;
/// Byte offset of `mod_ctx` in `__kalpa_rt`.
pub(crate) const RT_MOD_CTX_OFFSET: i32 = 112;
/// Byte offset of `handles: [u32; N]` in `__kalpa_rt`.
pub(crate) const RT_HANDLES_OFFSET: i32 = 120;

/// Unique key identifying a resolved host handle in `__kalpa_rt.handles`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct HandleKey {
    pub(crate) kind: u32,
    pub(crate) name: String,
    pub(crate) expected_hash: u64,
}

/// Runtime patch applied by `kalpa_module_init` after Slot 1 `resolve_handle`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HandlePatch {
    pub(crate) target: PatchTarget,
    pub(crate) byte_offset: u32,
    pub(crate) handle_idx: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PatchTarget {
    ReqComps,
    QueryTerms,
    ResAccess,
    Systems,
    Observers,
}

/// Per-system / per-observer `InState` synthetic resource indices & query metadata.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnitPlan {
    pub(crate) in_state_res_idx: HashMap<String, u32>,
    pub(crate) queries_offset: u32,
    pub(crate) res_offset: u32,
    pub(crate) res_count: u32,
}

/// Complete planned data layout and declared Cranelift `DataId`s for a [`MirModule`].
pub(crate) struct ModuleData {
    pub(crate) rt_data: DataId,
    pub(crate) strs_data: DataId,
    pub(crate) req_comps_data: Option<DataId>,
    pub(crate) qterms_data: Option<DataId>,
    pub(crate) res_data: Option<DataId>,
    pub(crate) sys_data: Option<DataId>,
    pub(crate) obs_data: Option<DataId>,
    pub(crate) md_p1_data: Option<DataId>,
    pub(crate) md_p2_data: DataId,
    pub(crate) handles: Vec<(HandleKey, (u32, u32))>,
    pub(crate) handle_map: HashMap<(u32, String), u32>,
    pub(crate) pre_p1_patches: Vec<HandlePatch>,
    pub(crate) post_p1_patches: Vec<HandlePatch>,
    pub(crate) has_locals: bool,
    pub(crate) has_runnables: bool,
    pub(crate) sys_plans: Vec<UnitPlan>,
    pub(crate) obs_plans: Vec<UnitPlan>,
    pub(crate) str_pool: StrPool,
    pub(crate) defaults_data: Option<DataId>,
    pub(crate) default_slices: BTreeMap<Vec<u8>, u32>,
}

/// Concatenated UTF-8 string pool stored in a single read-only `DataId`.
#[derive(Default)]
pub(crate) struct StrPool {
    pub(crate) bytes: Vec<u8>,
    cache: HashMap<String, (u32, u32)>,
}

impl StrPool {
    pub(crate) fn intern(&mut self, s: &str) -> (u32, u32) {
        if let Some(&loc) = self.cache.get(s) {
            return loc;
        }
        let off = self.bytes.len() as u32;
        let len = s.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.cache.insert(s.to_owned(), (off, len));
        (off, len)
    }
}

struct LocalComp<'a> {
    name: &'a str,
    schema_hash: u64,
    fields: &'a [MirField],
    default_bytes: &'a [u8],
    required_comps: &'a [String],
    size: u32,
    align: u32,
    flags: u32,
}

struct RelocEntry {
    offset: u32,
    data: DataId,
    addend: i64,
}

struct FuncRelocEntry {
    offset: u32,
    func: FuncId,
}

#[derive(Default)]
struct AssetInterner {
    str_pool: StrPool,
    handles: Vec<(HandleKey, (u32, u32))>,
    handle_map: HashMap<(u32, String), u32>,
    default_slices: BTreeMap<Vec<u8>, u32>,
    defaults_bytes: Vec<u8>,
}

impl AssetInterner {
    fn intern_str(&mut self, s: &str) -> (u32, u32) {
        self.str_pool.intern(s)
    }

    fn intern_handle(&mut self, kind: u32, name: &str, expected_hash: u64) -> u32 {
        let map_key = (kind, name.to_owned());
        if let Some(&idx) = self.handle_map.get(&map_key) {
            return idx;
        }
        let idx = self.handles.len() as u32;
        let str_loc = self.str_pool.intern(name);
        self.handles.push((
            HandleKey {
                kind,
                name: name.to_owned(),
                expected_hash,
            },
            str_loc,
        ));
        self.handle_map.insert(map_key, idx);
        idx
    }

    fn intern_defaults(&mut self, bytes: &[u8]) -> Option<u32> {
        if bytes.is_empty() {
            return None;
        }
        if let Some(&off) = self.default_slices.get(bytes) {
            return Some(off);
        }
        let aligned = align_up(self.defaults_bytes.len() as u32, 16) as usize;
        self.defaults_bytes.resize(aligned, 0);
        let off = self.defaults_bytes.len() as u32;
        self.defaults_bytes.extend_from_slice(bytes);
        self.default_slices.insert(bytes.to_vec(), off);
        Some(off)
    }
}

impl ModuleData {
    pub(crate) fn build<M: Module>(
        module: &mut M,
        mir: &MirModule,
        sys_funcs: &[FuncId],
        obs_funcs: &[FuncId],
    ) -> Result<Self, KratuError> {
        let mut intern = AssetInterner::default();
        let mod_name_str = intern.intern_str(&mir.name);
        // Reserve common diagnostic strings used by zero-trap guards & stack logs.
        for s in [
            "kratu_jit",
            "integer division by zero",
            "integer remainder by zero",
            "array index out of bounds",
            "loop fuel exhausted",
            "true",
            "false",
            "NaN",
            "inf",
            "<large>",
            "Entity(",
        ] {
            intern.intern_str(s);
        }

        // Collect schema hashes for ResolveHandle verification.
        let mut comp_schema_hashes = HashMap::new();
        let mut msg_schema_hashes = HashMap::new();
        let mut res_schema_hashes = HashMap::new();
        let mut evt_schema_hashes = HashMap::new();
        for c in &mir.components {
            comp_schema_hashes.insert(c.name.clone(), c.schema_hash);
        }
        for m in &mir.messages {
            msg_schema_hashes.insert(m.name.clone(), m.schema_hash);
        }
        for r in &mir.resources {
            res_schema_hashes.insert(r.name.clone(), r.schema_hash);
        }
        for e in &mir.events {
            evt_schema_hashes.insert(e.name.clone(), e.schema_hash);
        }

        // Collect local ComponentDesc items (components, resources, events, messages, relations).
        let mut local_comps: Vec<LocalComp<'_>> = Vec::new();
        let mut local_comp_idx: HashMap<&str, u32> = HashMap::new();
        for c in &mir.components {
            if !c.is_extern {
                let idx = local_comps.len() as u32;
                local_comp_idx.insert(&c.name, idx);
                local_comps.push(LocalComp {
                    name: &c.name,
                    schema_hash: c.schema_hash,
                    fields: &c.fields,
                    default_bytes: &c.default_bytes,
                    required_comps: &c.required_comps,
                    size: c.size,
                    align: c.align,
                    flags: c.flags,
                });
            }
        }
        for r in &mir.resources {
            if !r.is_extern {
                local_comps.push(LocalComp {
                    name: &r.name,
                    schema_hash: r.schema_hash,
                    fields: &r.fields,
                    default_bytes: &r.default_bytes,
                    required_comps: &[],
                    size: r.size,
                    align: r.align,
                    flags: COMP_FLAG_RESOURCE,
                });
            }
        }
        for e in &mir.events {
            if !e.is_extern {
                let flags = if e.is_entity_event {
                    COMP_FLAG_ENTITY_EVENT
                } else {
                    COMP_FLAG_GLOBAL_EVENT
                };
                local_comps.push(LocalComp {
                    name: &e.name,
                    schema_hash: e.schema_hash,
                    fields: &e.fields,
                    default_bytes: &e.default_bytes,
                    required_comps: &[],
                    size: e.size,
                    align: e.align,
                    flags,
                });
            }
        }
        for m in &mir.messages {
            if !m.is_extern {
                local_comps.push(LocalComp {
                    name: &m.name,
                    schema_hash: m.schema_hash,
                    fields: &m.fields,
                    default_bytes: &m.default_bytes,
                    required_comps: &[],
                    size: m.size,
                    align: m.align,
                    flags: m.flags | COMP_FLAG_MESSAGE,
                });
            }
        }
        for rel in &mir.relations {
            local_comps.push(LocalComp {
                name: rel,
                schema_hash: 0,
                fields: &[],
                default_bytes: &[],
                required_comps: &[],
                size: 8,
                align: 8,
                flags: COMP_FLAG_RELATION,
            });
        }

        let has_locals = !local_comps.is_empty() || !mir.states.is_empty();
        let sched_entries: Vec<_> = mir.schedules.iter().filter(|s| !s.is_extern_sys).collect();
        let has_runnables = !sched_entries.is_empty() || !mir.observers.is_empty();

        // Intern all FieldDesc & default_bytes for local components.
        let mut field_bytes = Vec::new();
        let mut field_relocs = Vec::new();
        let mut req_comps_bytes = Vec::new();
        let mut pre_p1_patches = Vec::new();
        let mut comp_bytes = Vec::new();
        let mut comp_relocs = Vec::new();

        for lc in &local_comps {
            let name_loc = intern.intern_str(lc.name);
            let first_field_off = field_bytes.len() as u32;
            let mut semantic_fields = 0u16;
            for f in lc.fields {
                if f.is_padding {
                    continue;
                }
                semantic_fields = semantic_fields.saturating_add(1);
                let f_off = field_bytes.len() as u32;
                let fname_loc = intern.intern_str(&f.name);
                field_bytes.resize(f_off as usize + 40, 0);
                write_str_len(&mut field_bytes, f_off as usize, fname_loc.1);
                field_relocs.push((f_off, fname_loc.0));
                write_u64(&mut field_bytes, f_off as usize + 16, f.type_hash);
                write_u32(&mut field_bytes, f_off as usize + 24, f.type_tag);
                write_u32(&mut field_bytes, f_off as usize + 28, f.offset);
                write_u32(&mut field_bytes, f_off as usize + 32, f.size);
                write_u32(&mut field_bytes, f_off as usize + 36, f.align);
            }

            let def_off = intern.intern_defaults(lc.default_bytes);

            let first_req_off = req_comps_bytes.len() as u32;
            for req_name in lc.required_comps {
                let r_off = req_comps_bytes.len() as u32;
                req_comps_bytes.resize(r_off as usize + 4, 0);
                if let Some(&loc_idx) = local_comp_idx.get(req_name.as_str()) {
                    write_u32(
                        &mut req_comps_bytes,
                        r_off as usize,
                        LOCAL_COMP_HANDLE_BIT | loc_idx,
                    );
                } else {
                    let h = comp_schema_hashes.get(req_name).copied().unwrap_or(0);
                    let h_idx = intern.intern_handle(RESOLVE_KIND_COMP, req_name, h);
                    pre_p1_patches.push(HandlePatch {
                        target: PatchTarget::ReqComps,
                        byte_offset: r_off,
                        handle_idx: h_idx,
                    });
                }
            }

            let c_off = comp_bytes.len() as u32;
            comp_bytes.resize(c_off as usize + 64, 0);
            write_str_len(&mut comp_bytes, c_off as usize, name_loc.1);
            comp_relocs.push((c_off, CompReloc::Str(name_loc.0)));
            write_u64(&mut comp_bytes, c_off as usize + 16, lc.schema_hash);
            if semantic_fields > 0 {
                comp_relocs.push((c_off + 24, CompReloc::Field(first_field_off)));
            }
            if let Some(doff) = def_off {
                comp_relocs.push((c_off + 32, CompReloc::Default(doff)));
            }
            if !lc.required_comps.is_empty() {
                comp_relocs.push((c_off + 40, CompReloc::ReqComp(first_req_off)));
            }
            write_u32(&mut comp_bytes, c_off as usize + 48, lc.size);
            write_u32(&mut comp_bytes, c_off as usize + 52, lc.align.max(1));
            write_u32(&mut comp_bytes, c_off as usize + 56, lc.flags);
            write_u16(&mut comp_bytes, c_off as usize + 60, semantic_fields);
            write_u16(
                &mut comp_bytes,
                c_off as usize + 62,
                lc.required_comps.len() as u16,
            );
        }

        // StateDesc[].
        let mut state_bytes = Vec::new();
        let mut state_relocs = Vec::new();
        for st in &mir.states {
            let s_off = state_bytes.len() as u32;
            state_bytes.resize(s_off as usize + 48, 0);
            let sname = intern.intern_str(&st.name);
            write_str_len(&mut state_bytes, s_off as usize, sname.1);
            state_relocs.push((s_off, sname.0));
            if let Some((parent_name, p_var)) = &st.parent {
                let pname = intern.intern_str(parent_name);
                write_str_len(&mut state_bytes, s_off as usize + 16, pname.1);
                state_relocs.push((s_off + 16, pname.0));
                write_u32(&mut state_bytes, s_off as usize + 32, *p_var);
            }
            write_u32(
                &mut state_bytes,
                s_off as usize + 36,
                st.variants.len() as u32,
            );
            write_u32(&mut state_bytes, s_off as usize + 40, st.default_variant);
        }

        // Collect all QueryDesc / QueryTermDesc / ResourceAccessDesc and runtime handles.
        let mut qterms_bytes = Vec::new();
        let mut queries_bytes = Vec::new();
        let mut query_relocs = Vec::new();
        let mut res_bytes = Vec::new();
        let mut post_p1_patches = Vec::new();

        let mut build_queries_and_res = |queries: &[MirQueryChain],
                                         params: &[crate::mir::MirResParam],
                                         body: &[MirStmt],
                                         intern: &mut AssetInterner|
         -> UnitPlan {
            let mut plan = UnitPlan {
                queries_offset: queries_bytes.len() as u32,
                res_offset: res_bytes.len() as u32,
                ..UnitPlan::default()
            };
            for q in queries {
                let q_off = queries_bytes.len() as u32;
                queries_bytes.resize(q_off as usize + 16, 0);
                let first_qt_off = qterms_bytes.len() as u32;
                let mut term_count = 0u32;
                for t in &q.terms {
                    if t.access == MirQueryAccess::Entity {
                        continue;
                    }
                    term_count += 1;
                    let qt_off = qterms_bytes.len() as u32;
                    qterms_bytes.resize(qt_off as usize + 8, 0);
                    let (rkind, rhash) = if q.is_message {
                        (
                            RESOLVE_KIND_MSG,
                            msg_schema_hashes.get(&t.comp_name).copied().unwrap_or(0),
                        )
                    } else if t.is_relation {
                        (RESOLVE_KIND_REL, 0)
                    } else {
                        (
                            RESOLVE_KIND_COMP,
                            comp_schema_hashes.get(&t.comp_name).copied().unwrap_or(0),
                        )
                    };
                    let h_idx = intern.intern_handle(rkind, &t.comp_name, rhash);
                    post_p1_patches.push(HandlePatch {
                        target: PatchTarget::QueryTerms,
                        byte_offset: qt_off,
                        handle_idx: h_idx,
                    });
                    let flags = query_term_flags(t.access, t.sparse);
                    write_u32(&mut qterms_bytes, qt_off as usize + 4, flags);
                }
                if term_count > 0 {
                    query_relocs.push((q_off, first_qt_off));
                }
                write_u32(&mut queries_bytes, q_off as usize + 8, term_count);
                let q_flags = if q.is_message {
                    QUERY_KIND_MESSAGE
                } else {
                    QUERY_KIND_ECS
                };
                write_u32(&mut queries_bytes, q_off as usize + 12, q_flags);
            }

            for p in params {
                let r_off = res_bytes.len() as u32;
                res_bytes.resize(r_off as usize + 8, 0);
                let rhash = res_schema_hashes.get(&p.res_name).copied().unwrap_or(0);
                let h_idx = intern.intern_handle(RESOLVE_KIND_RES, &p.res_name, rhash);
                post_p1_patches.push(HandlePatch {
                    target: PatchTarget::ResAccess,
                    byte_offset: r_off,
                    handle_idx: h_idx,
                });
                let flags = if p.mutable {
                    COL_FLAG_WRITE | COL_FLAG_READ
                } else {
                    COL_FLAG_READ
                };
                write_u32(&mut res_bytes, r_off as usize + 4, flags);
                plan.res_count += 1;
            }

            // Append synthetic ResourceAccessDesc for any `InState` expressions in body/queries.
            let mut in_states = Vec::new();
            collect_in_states_stmts(body, &mut in_states);
            for st_name in in_states {
                let idx = plan.res_count;
                plan.in_state_res_idx.insert(st_name.clone(), idx);
                let r_off = res_bytes.len() as u32;
                res_bytes.resize(r_off as usize + 8, 0);
                let h_idx = intern.intern_handle(RESOLVE_KIND_STATE, &st_name, 0);
                post_p1_patches.push(HandlePatch {
                    target: PatchTarget::ResAccess,
                    byte_offset: r_off,
                    handle_idx: h_idx,
                });
                write_u32(&mut res_bytes, r_off as usize + 4, COL_FLAG_READ);
                plan.res_count += 1;
            }
            plan
        };

        let mut sys_plans = Vec::with_capacity(mir.systems.len());
        for sys in &mir.systems {
            let p = build_queries_and_res(&sys.queries, &sys.params, &sys.body, &mut intern);
            sys_plans.push(p);
        }
        let mut obs_plans = Vec::with_capacity(mir.observers.len());
        for obs in &mir.observers {
            let p = build_queries_and_res(&obs.queries, &obs.params, &obs.body, &mut intern);
            obs_plans.push(p);
        }

        // Collect all runtime command handles & default_bytes referenced by Spawn/Insert/Trigger/SendMsg/etc.
        let hashes = SchemaMaps {
            comp: &comp_schema_hashes,
            evt: &evt_schema_hashes,
            msg: &msg_schema_hashes,
        };
        for hfn in &mir.helper_fns {
            collect_cmd_assets_stmts(&hfn.body, &hashes, &mut intern);
        }
        for sys in &mir.systems {
            collect_cmd_assets_stmts(&sys.body, &hashes, &mut intern);
        }
        for obs in &mir.observers {
            collect_cmd_assets_stmts(&obs.body, &hashes, &mut intern);
        }

        // Build SystemDesc[] (skipping `is_extern_sys == true`).
        let mut sys_idx_by_name = HashMap::new();
        for (i, s) in mir.systems.iter().enumerate() {
            sys_idx_by_name.insert(s.name.as_str(), i);
        }

        let mut sys_bytes = Vec::new();
        let mut sys_str_relocs = Vec::new();
        let mut sys_fn_relocs = Vec::new();
        let mut sys_data_relocs = Vec::new();

        for sched in &sched_entries {
            let Some(&s_idx) = sys_idx_by_name.get(sched.system.as_str()) else {
                return Err(KratuError::Codegen(format!(
                    "schedule references unknown system `{}`",
                    sched.system
                )));
            };
            let mir_sys = &mir.systems[s_idx];
            let plan = &sys_plans[s_idx];
            let off = sys_bytes.len() as u32;
            sys_bytes.resize(off as usize + 128, 0);

            let name_loc = intern.intern_str(&sched.system);
            write_str_len(&mut sys_bytes, off as usize, name_loc.1);
            sys_str_relocs.push((off, name_loc.0));

            let sched_loc = intern.intern_str(&sched.schedule);
            write_str_len(&mut sys_bytes, off as usize + 16, sched_loc.1);
            sys_str_relocs.push((off + 16, sched_loc.0));

            if let Some(set_name) = &sched.set_name {
                let loc = intern.intern_str(set_name);
                write_str_len(&mut sys_bytes, off as usize + 32, loc.1);
                sys_str_relocs.push((off + 32, loc.0));
            }
            if let Some(before) = &sched.before_set {
                let loc = intern.intern_str(before);
                write_str_len(&mut sys_bytes, off as usize + 48, loc.1);
                sys_str_relocs.push((off + 48, loc.0));
            }
            if let Some(after) = &sched.after_set {
                let loc = intern.intern_str(after);
                write_str_len(&mut sys_bytes, off as usize + 64, loc.1);
                sys_str_relocs.push((off + 64, loc.0));
            }

            sys_fn_relocs.push(FuncRelocEntry {
                offset: off + 80,
                func: sys_funcs[s_idx],
            });
            if !mir_sys.queries.is_empty() {
                sys_data_relocs.push((off + 88, true, plan.queries_offset));
            }
            if plan.res_count > 0 {
                sys_data_relocs.push((off + 96, false, plan.res_offset));
            }
            if let Some((st, var)) = &sched.schedule_state {
                let h_idx = intern.intern_handle(RESOLVE_KIND_STATE, st, 0);
                post_p1_patches.push(HandlePatch {
                    target: PatchTarget::Systems,
                    byte_offset: off + 104,
                    handle_idx: h_idx,
                });
                write_u32(&mut sys_bytes, off as usize + 108, *var);
            }
            if let Some((st, var)) = &sched.when_state {
                let h_idx = intern.intern_handle(RESOLVE_KIND_STATE, st, 0);
                post_p1_patches.push(HandlePatch {
                    target: PatchTarget::Systems,
                    byte_offset: off + 112,
                    handle_idx: h_idx,
                });
                write_u32(&mut sys_bytes, off as usize + 116, *var);
            }
            write_u16(
                &mut sys_bytes,
                off as usize + 120,
                mir_sys.queries.len() as u16,
            );
            write_u16(&mut sys_bytes, off as usize + 122, plan.res_count as u16);
            let mut flags = if mir_sys.is_par { SYS_FLAG_PARALLEL } else { 0 };
            flags |= match sched.once_phase {
                Some(MirOncePhase::Pre) => SYS_FLAG_ONCE_PRE,
                Some(MirOncePhase::Post) => SYS_FLAG_ONCE_POST,
                None => 0,
            };
            write_u32(&mut sys_bytes, off as usize + 124, flags);
        }

        // Build ObserverDesc[].
        let mut obs_bytes = Vec::new();
        let mut obs_str_relocs = Vec::new();
        let mut obs_fn_relocs = Vec::new();
        let mut obs_data_relocs = Vec::new();
        for (o_idx, obs) in mir.observers.iter().enumerate() {
            let plan = &obs_plans[o_idx];
            let off = obs_bytes.len() as u32;
            obs_bytes.resize(off as usize + 64, 0);

            let name_loc = intern.intern_str(&obs.name);
            write_str_len(&mut obs_bytes, off as usize, name_loc.1);
            obs_str_relocs.push((off, name_loc.0));

            let (rkind, rhash, obs_flags) = match obs.kind {
                MirObserverKind::Global | MirObserverKind::Entity => (
                    RESOLVE_KIND_EVENT,
                    evt_schema_hashes
                        .get(&obs.target_name)
                        .copied()
                        .unwrap_or(0),
                    0u32,
                ),
                MirObserverKind::OnAdd => (
                    RESOLVE_KIND_COMP,
                    comp_schema_hashes
                        .get(&obs.target_name)
                        .copied()
                        .unwrap_or(0),
                    OBS_FLAG_ON_ADD,
                ),
                MirObserverKind::OnRemove => (
                    RESOLVE_KIND_COMP,
                    comp_schema_hashes
                        .get(&obs.target_name)
                        .copied()
                        .unwrap_or(0),
                    OBS_FLAG_ON_REMOVE,
                ),
            };
            let h_idx = intern.intern_handle(rkind, &obs.target_name, rhash);
            post_p1_patches.push(HandlePatch {
                target: PatchTarget::Observers,
                byte_offset: off + 16,
                handle_idx: h_idx,
            });
            write_u32(&mut obs_bytes, off as usize + 20, obs.queries.len() as u32);
            obs_fn_relocs.push(FuncRelocEntry {
                offset: off + 32,
                func: obs_funcs[o_idx],
            });
            if !obs.queries.is_empty() {
                obs_data_relocs.push((off + 40, true, plan.queries_offset));
            }
            if plan.res_count > 0 {
                obs_data_relocs.push((off + 48, false, plan.res_offset));
            }
            write_u32(&mut obs_bytes, off as usize + 56, plan.res_count);
            write_u32(&mut obs_bytes, off as usize + 60, obs_flags);
        }

        // Declare `__kalpa_strs` upfront so relocations can reference it; define bytes after codegen.
        let rt_size = RT_HANDLES_OFFSET as usize + intern.handles.len() * 4;
        let rt_data = define_zero_data(module, "__kalpa_rt", true, 8, rt_size)?;

        let strs_data = module.declare_data("__kalpa_strs", Linkage::Local, false, false)?;
        let defaults_data = if intern.defaults_bytes.is_empty() {
            None
        } else {
            Some(define_ro_bytes(
                module,
                "__kalpa_defaults",
                16,
                intern.defaults_bytes,
            )?)
        };
        let fields_data = if field_bytes.is_empty() {
            None
        } else {
            let relocs: Vec<RelocEntry> = field_relocs
                .into_iter()
                .map(|(offset, s_off)| RelocEntry {
                    offset,
                    data: strs_data,
                    addend: i64::from(s_off),
                })
                .collect();
            Some(define_reloc_data(
                module,
                "__kalpa_fields",
                false,
                8,
                field_bytes,
                &relocs,
                &[],
            )?)
        };
        let req_comps_data = if req_comps_bytes.is_empty() {
            None
        } else {
            Some(define_reloc_data(
                module,
                "__kalpa_req_comps",
                true,
                4,
                req_comps_bytes,
                &[],
                &[],
            )?)
        };
        let comps_data = if comp_bytes.is_empty() {
            None
        } else {
            let mut relocs = Vec::with_capacity(comp_relocs.len());
            for (offset, kind) in comp_relocs {
                match kind {
                    CompReloc::Str(so) => relocs.push(RelocEntry {
                        offset,
                        data: strs_data,
                        addend: i64::from(so),
                    }),
                    CompReloc::Field(fo) => {
                        if let Some(fd) = fields_data {
                            relocs.push(RelocEntry {
                                offset,
                                data: fd,
                                addend: i64::from(fo),
                            });
                        }
                    }
                    CompReloc::Default(doff) => {
                        if let Some(dd) = defaults_data {
                            relocs.push(RelocEntry {
                                offset,
                                data: dd,
                                addend: i64::from(doff),
                            });
                        }
                    }
                    CompReloc::ReqComp(ro) => {
                        if let Some(rd) = req_comps_data {
                            relocs.push(RelocEntry {
                                offset,
                                data: rd,
                                addend: i64::from(ro),
                            });
                        }
                    }
                }
            }
            Some(define_reloc_data(
                module,
                "__kalpa_comps",
                false,
                8,
                comp_bytes,
                &relocs,
                &[],
            )?)
        };
        let states_data = if state_bytes.is_empty() {
            None
        } else {
            let relocs: Vec<RelocEntry> = state_relocs
                .into_iter()
                .map(|(offset, so)| RelocEntry {
                    offset,
                    data: strs_data,
                    addend: i64::from(so),
                })
                .collect();
            Some(define_reloc_data(
                module,
                "__kalpa_states",
                false,
                8,
                state_bytes,
                &relocs,
                &[],
            )?)
        };
        let qterms_data = if qterms_bytes.is_empty() {
            None
        } else {
            Some(define_reloc_data(
                module,
                "__kalpa_qterms",
                true,
                4,
                qterms_bytes,
                &[],
                &[],
            )?)
        };
        let queries_data = if queries_bytes.is_empty() {
            None
        } else {
            let relocs: Vec<RelocEntry> = query_relocs
                .into_iter()
                .filter_map(|(offset, qt_off)| {
                    qterms_data.map(|qd| RelocEntry {
                        offset,
                        data: qd,
                        addend: i64::from(qt_off),
                    })
                })
                .collect();
            Some(define_reloc_data(
                module,
                "__kalpa_queries",
                false,
                8,
                queries_bytes,
                &relocs,
                &[],
            )?)
        };
        let res_data = if res_bytes.is_empty() {
            None
        } else {
            Some(define_reloc_data(
                module,
                "__kalpa_res",
                true,
                4,
                res_bytes,
                &[],
                &[],
            )?)
        };
        let sys_data = if sys_bytes.is_empty() {
            None
        } else {
            let mut relocs = Vec::new();
            for (offset, so) in sys_str_relocs {
                relocs.push(RelocEntry {
                    offset,
                    data: strs_data,
                    addend: i64::from(so),
                });
            }
            for (offset, is_q, add) in sys_data_relocs {
                let target = if is_q { queries_data } else { res_data };
                if let Some(d) = target {
                    relocs.push(RelocEntry {
                        offset,
                        data: d,
                        addend: i64::from(add),
                    });
                }
            }
            Some(define_reloc_data(
                module,
                "__kalpa_sys",
                true,
                8,
                sys_bytes,
                &relocs,
                &sys_fn_relocs,
            )?)
        };
        let obs_data = if obs_bytes.is_empty() {
            None
        } else {
            let mut relocs = Vec::new();
            for (offset, so) in obs_str_relocs {
                relocs.push(RelocEntry {
                    offset,
                    data: strs_data,
                    addend: i64::from(so),
                });
            }
            for (offset, is_q, add) in obs_data_relocs {
                let target = if is_q { queries_data } else { res_data };
                if let Some(d) = target {
                    relocs.push(RelocEntry {
                        offset,
                        data: d,
                        addend: i64::from(add),
                    });
                }
            }
            Some(define_reloc_data(
                module,
                "__kalpa_obs",
                true,
                8,
                obs_bytes,
                &relocs,
                &obs_fn_relocs,
            )?)
        };

        let md_p1_data = if has_locals {
            Some(define_module_desc(
                module,
                "__kalpa_md_p1",
                strs_data,
                mod_name_str,
                comps_data,
                local_comps.len() as u32,
                states_data,
                mir.states.len() as u32,
                None,
                0,
                None,
                0,
            )?)
        } else {
            None
        };
        let md_p2_data = define_module_desc(
            module,
            "__kalpa_md_p2",
            strs_data,
            mod_name_str,
            None,
            0,
            None,
            0,
            sys_data,
            sched_entries.len() as u32,
            obs_data,
            mir.observers.len() as u32,
        )?;

        Ok(Self {
            rt_data,
            strs_data,
            req_comps_data,
            qterms_data,
            res_data,
            sys_data,
            obs_data,
            md_p1_data,
            md_p2_data,
            handles: intern.handles,
            handle_map: intern.handle_map,
            pre_p1_patches,
            post_p1_patches,
            has_locals,
            has_runnables,
            sys_plans,
            obs_plans,
            str_pool: intern.str_pool,
            defaults_data,
            default_slices: intern.default_slices,
        })
    }

    pub(crate) fn handle_index(&self, kind: u32, name: &str) -> Result<u32, KratuError> {
        self.handle_map
            .get(&(kind, name.to_owned()))
            .copied()
            .ok_or_else(|| {
                KratuError::Codegen(format!("unregistered handle `{name}` (kind={kind})"))
            })
    }

    pub(crate) fn patch_target_data(&self, target: PatchTarget) -> Option<DataId> {
        match target {
            PatchTarget::ReqComps => self.req_comps_data,
            PatchTarget::QueryTerms => self.qterms_data,
            PatchTarget::ResAccess => self.res_data,
            PatchTarget::Systems => self.sys_data,
            PatchTarget::Observers => self.obs_data,
        }
    }

    pub(crate) fn define_strs<M: Module>(&self, module: &mut M) -> Result<(), KratuError> {
        let mut desc = DataDescription::new();
        desc.set_align(1);
        let bytes = if self.str_pool.bytes.is_empty() {
            vec![0u8]
        } else {
            self.str_pool.bytes.clone()
        };
        desc.define(bytes.into_boxed_slice());
        module.define_data(self.strs_data, &desc)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum CompReloc {
    Str(u32),
    Field(u32),
    Default(u32),
    ReqComp(u32),
}

/// Maps a [`MirQueryAccess`] + `sparse` flag to `kalpa_abi` `QueryTermDesc.flags`.
pub(crate) fn query_term_flags(access: MirQueryAccess, sparse: bool) -> u32 {
    let mut f = match access {
        MirQueryAccess::Entity => 0,
        MirQueryAccess::Read => COL_FLAG_READ | COL_FLAG_UNTRACKED,
        MirQueryAccess::Write => COL_FLAG_READ | COL_FLAG_WRITE,
        MirQueryAccess::OptRead => COL_FLAG_READ | COL_FLAG_OPTIONAL | COL_FLAG_UNTRACKED,
        MirQueryAccess::OptWrite => COL_FLAG_READ | COL_FLAG_WRITE | COL_FLAG_OPTIONAL,
        MirQueryAccess::With => TERM_FILTER_WITH,
        MirQueryAccess::Without => TERM_FILTER_WITHOUT,
        MirQueryAccess::Changed => COL_FLAG_READ | TERM_FILTER_CHANGED,
        MirQueryAccess::Added => COL_FLAG_READ | TERM_FILTER_ADDED,
    };
    if sparse
        && !matches!(
            access,
            MirQueryAccess::With | MirQueryAccess::Without | MirQueryAccess::Entity
        )
    {
        f |= COL_FLAG_SPARSE;
    }
    f
}

struct SchemaMaps<'a> {
    comp: &'a HashMap<String, u64>,
    evt: &'a HashMap<String, u64>,
    msg: &'a HashMap<String, u64>,
}

fn collect_spawn_assets(sp: &MirSpawn, hashes: &SchemaMaps<'_>, intern: &mut AssetInterner) {
    for c in &sp.comps {
        let h = hashes.comp.get(&c.comp_name).copied().unwrap_or(0);
        intern.intern_handle(RESOLVE_KIND_COMP, &c.comp_name, h);
        intern.intern_defaults(&c.default_bytes);
    }
    for ch in &sp.children {
        collect_spawn_assets(ch, hashes, intern);
    }
}

fn collect_cmd_assets_stmts(
    stmts: &[MirStmt],
    hashes: &SchemaMaps<'_>,
    intern: &mut AssetInterner,
) {
    walk_stmts(stmts, &mut |stmt_or_expr| match stmt_or_expr {
        WalkItem::Stmt(s) => match s {
            MirStmt::Spawn(sp) | MirStmt::SpawnBatch { item: sp, .. } => {
                collect_spawn_assets(sp, hashes, intern);
            }
            MirStmt::Insert { comps, .. } => {
                for c in comps {
                    let h = hashes.comp.get(&c.comp_name).copied().unwrap_or(0);
                    intern.intern_handle(RESOLVE_KIND_COMP, &c.comp_name, h);
                    intern.intern_defaults(&c.default_bytes);
                }
            }
            MirStmt::Remove { comps, .. } => {
                for c in comps {
                    let h = hashes.comp.get(c).copied().unwrap_or(0);
                    intern.intern_handle(RESOLVE_KIND_COMP, c, h);
                }
            }
            MirStmt::SetState { state, .. } => {
                intern.intern_handle(RESOLVE_KIND_STATE, state, 0);
            }
            MirStmt::AddRelation { rel, .. } | MirStmt::RemoveRelation { rel, .. } => {
                intern.intern_handle(RESOLVE_KIND_REL, rel, 0);
            }
            MirStmt::Trigger { event, .. } => {
                let h = hashes.evt.get(event).copied().unwrap_or(0);
                intern.intern_handle(RESOLVE_KIND_EVENT, event, h);
            }
            MirStmt::SendMsg { message, .. } => {
                let h = hashes.msg.get(message).copied().unwrap_or(0);
                intern.intern_handle(RESOLVE_KIND_MSG, message, h);
            }
            MirStmt::QueryChain(q) => collect_query_sink_assets(q, hashes, intern),
            _ => {}
        },
        WalkItem::Expr(e) => match e {
            MirExpr::StateHandle(st) => {
                intern.intern_handle(RESOLVE_KIND_STATE, st, 0);
            }
            MirExpr::ConstructStruct { default_bytes, .. } => {
                intern.intern_defaults(default_bytes);
            }
            MirExpr::QueryExpr(q) => collect_query_sink_assets(q, hashes, intern),
            _ => {}
        },
    });
}

fn collect_query_sink_assets(
    q: &MirQueryChain,
    hashes: &SchemaMaps<'_>,
    intern: &mut AssetInterner,
) {
    match &q.sink {
        MirSink::SpawnBatch { item, .. } => collect_spawn_assets(item, hashes, intern),
        MirSink::Trigger { event, .. } => {
            let h = hashes.evt.get(event).copied().unwrap_or(0);
            intern.intern_handle(RESOLVE_KIND_EVENT, event, h);
        }
        MirSink::SendMsg { message, .. } => {
            let h = hashes.msg.get(message).copied().unwrap_or(0);
            intern.intern_handle(RESOLVE_KIND_MSG, message, h);
        }
        _ => {}
    }
}

pub(crate) fn collect_in_states_stmts(stmts: &[MirStmt], out: &mut Vec<String>) {
    walk_stmts(stmts, &mut |item| {
        if let WalkItem::Expr(MirExpr::InState { state, .. }) = item
            && !out.contains(state)
        {
            out.push(state.clone());
        }
    });
}

enum WalkItem<'a> {
    Stmt(&'a MirStmt),
    Expr(&'a MirExpr),
}

fn walk_stmts(stmts: &[MirStmt], cb: &mut dyn FnMut(WalkItem<'_>)) {
    for s in stmts {
        cb(WalkItem::Stmt(s));
        match s {
            MirStmt::Let { expr, .. } | MirStmt::Return(Some(expr)) => walk_expr(expr, cb),
            MirStmt::Assign { target, expr, .. } => {
                walk_lvalue(target, cb);
                walk_expr(expr, cb);
            }
            MirStmt::Spawn(sp) => walk_spawn_exprs(sp, cb),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                walk_expr(start, cb);
                walk_expr(end, cb);
                walk_spawn_exprs(item, cb);
            }
            MirStmt::Insert { entity, comps } => {
                walk_expr(entity, cb);
                for c in comps {
                    for (_, ex) in &c.field_writes {
                        walk_expr(ex, cb);
                    }
                }
            }
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                walk_expr(entity, cb);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                walk_expr(src, cb);
                walk_expr(dst, cb);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    walk_expr(t, cb);
                }
                walk_expr(payload, cb);
            }
            MirStmt::SendMsg { payload, .. } => walk_expr(payload, cb),
            MirStmt::QueryChain(q) => walk_query(q, cb),
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    walk_expr(a, cb);
                }
            }
            MirStmt::Assert { cond, .. } => walk_expr(cond, cb),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_expr(cond, cb);
                walk_stmts(then_body, cb);
                walk_stmts(else_body, cb);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                walk_expr(scrutinee, cb);
                for (_, body) in arms {
                    walk_stmts(body, cb);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                walk_expr(start, cb);
                walk_expr(end, cb);
                walk_stmts(body, cb);
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::Return(None) => {}
        }
    }
}

fn walk_lvalue(lv: &MirLValue, cb: &mut dyn FnMut(WalkItem<'_>)) {
    match lv {
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
        MirLValue::Field { base, .. } => walk_lvalue(base, cb),
        MirLValue::Index { base, index, .. } => {
            walk_lvalue(base, cb);
            walk_expr(index, cb);
        }
    }
}

fn walk_spawn_exprs(sp: &MirSpawn, cb: &mut dyn FnMut(WalkItem<'_>)) {
    for c in &sp.comps {
        for (_, ex) in &c.field_writes {
            walk_expr(ex, cb);
        }
    }
    for ch in &sp.children {
        walk_spawn_exprs(ch, cb);
    }
}

fn walk_query(q: &MirQueryChain, cb: &mut dyn FnMut(WalkItem<'_>)) {
    if let Some(e) = &q.named_target {
        walk_expr(e, cb);
    }
    if let Some(e) = &q.entity_target {
        walk_expr(e, cb);
    }
    if let Some(e) = &q.filter {
        walk_expr(e, cb);
    }
    match &q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => walk_stmts(body, cb),
        MirSink::SpawnBatch { item, .. } => walk_spawn_exprs(item, cb),
        MirSink::Trigger {
            payload, target, ..
        } => {
            walk_expr(payload, cb);
            if let Some(t) = target {
                walk_expr(t, cb);
            }
        }
        MirSink::SendMsg { payload, .. } => walk_expr(payload, cb),
        MirSink::Reduce { init, expr, .. } => {
            walk_expr(init, cb);
            walk_expr(expr, cb);
        }
        MirSink::Any { expr } => walk_expr(expr, cb),
        MirSink::Despawn | MirSink::Count => {}
    }
}

fn walk_expr(e: &MirExpr, cb: &mut dyn FnMut(WalkItem<'_>)) {
    cb(WalkItem::Expr(e));
    match e {
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => walk_expr(base, cb),
        MirExpr::Index { base, index, .. } => {
            walk_expr(base, cb);
            walk_expr(index, cb);
        }
        MirExpr::Binary { lhs, rhs, .. } => {
            walk_expr(lhs, cb);
            walk_expr(rhs, cb);
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for a in elems {
                walk_expr(a, cb);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
            for (_, ex) in field_writes {
                walk_expr(ex, cb);
            }
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            walk_expr(expr, cb);
            if let Some(d) = default {
                walk_expr(d, cb);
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
            walk_expr(cond, cb);
            walk_stmts(then_body, cb);
            if let Some(v) = then_val {
                walk_expr(v, cb);
            }
            walk_stmts(else_body, cb);
            if let Some(v) = else_val {
                walk_expr(v, cb);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            walk_expr(scrutinee, cb);
            for (_, body, tail) in arms {
                walk_stmts(body, cb);
                if let Some(v) = tail {
                    walk_expr(v, cb);
                }
            }
        }
        MirExpr::QueryExpr(q) => walk_query(q, cb),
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

#[allow(clippy::too_many_arguments)]
fn define_module_desc<M: Module>(
    module: &mut M,
    name: &str,
    strs_data: DataId,
    mod_name: (u32, u32),
    comps: Option<DataId>,
    comp_count: u32,
    states: Option<DataId>,
    state_count: u32,
    systems: Option<DataId>,
    sys_count: u32,
    observers: Option<DataId>,
    obs_count: u32,
) -> Result<DataId, KratuError> {
    let mut bytes = vec![0u8; 88];
    write_u32(&mut bytes, 0, 88);
    write_u32(&mut bytes, 4, ABI_VERSION);
    write_str_len(&mut bytes, 8, mod_name.1);
    write_u32(&mut bytes, 32, comp_count);
    write_u32(&mut bytes, 36, state_count);
    write_u32(&mut bytes, 56, sys_count);
    write_u32(&mut bytes, 60, obs_count);
    let mut relocs = vec![RelocEntry {
        offset: 8,
        data: strs_data,
        addend: i64::from(mod_name.0),
    }];
    if let Some(d) = comps {
        relocs.push(RelocEntry {
            offset: 24,
            data: d,
            addend: 0,
        });
    }
    if let Some(d) = states {
        relocs.push(RelocEntry {
            offset: 40,
            data: d,
            addend: 0,
        });
    }
    if let Some(d) = systems {
        relocs.push(RelocEntry {
            offset: 48,
            data: d,
            addend: 0,
        });
    }
    if let Some(d) = observers {
        relocs.push(RelocEntry {
            offset: 64,
            data: d,
            addend: 0,
        });
    }
    define_reloc_data(module, name, false, 8, bytes, &relocs, &[])
}

fn define_zero_data<M: Module>(
    module: &mut M,
    name: &str,
    writable: bool,
    align: u64,
    size: usize,
) -> Result<DataId, KratuError> {
    let id = module.declare_data(name, Linkage::Local, writable, false)?;
    let mut desc = DataDescription::new();
    desc.set_align(align);
    desc.define_zeroinit(size.max(1));
    module.define_data(id, &desc)?;
    Ok(id)
}

fn define_ro_bytes<M: Module>(
    module: &mut M,
    name: &str,
    align: u64,
    bytes: Vec<u8>,
) -> Result<DataId, KratuError> {
    define_reloc_data(module, name, false, align, bytes, &[], &[])
}

fn define_reloc_data<M: Module>(
    module: &mut M,
    name: &str,
    writable: bool,
    align: u64,
    bytes: Vec<u8>,
    data_relocs: &[RelocEntry],
    func_relocs: &[FuncRelocEntry],
) -> Result<DataId, KratuError> {
    let id = module.declare_data(name, Linkage::Local, writable, false)?;
    let mut desc = DataDescription::new();
    desc.set_align(align);
    desc.define(bytes.into_boxed_slice());
    for r in data_relocs {
        let gv = module.declare_data_in_data(r.data, &mut desc);
        desc.write_data_addr(r.offset, gv, r.addend);
    }
    for fr in func_relocs {
        let fref = module.declare_func_in_data(fr.func, &mut desc);
        desc.write_function_addr(fr.offset, fref);
    }
    module.define_data(id, &desc)?;
    Ok(id)
}

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn write_str_len(buf: &mut [u8], str_view_off: usize, len: u32) {
    write_u64(buf, str_view_off + 8, u64::from(len));
}
