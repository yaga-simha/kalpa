//! 32-bit `kalpa_abi` static descriptor layout and single-segment relocation packer for WASM.
//!
//! Mirrors `crates/kratu/src/jit/data.rs` using exact compiler-verified `wasm32` (`32-bit`)
//! wire sizes and alignments, packing every static section into one contiguous linear-memory
//! image anchored at `global.get $__memory_base`.

use std::collections::{BTreeMap, HashMap};

use kalpa_abi::{
    ABI_VERSION, COL_FLAG_OPTIONAL, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED,
    COL_FLAG_WRITE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RELATION, COMP_FLAG_RESOURCE, LOCAL_COMP_HANDLE_BIT, OBS_FLAG_ON_ADD,
    OBS_FLAG_ON_REMOVE, OBS_FLAG_TEMPLATE, QUERY_KIND_ECS, QUERY_KIND_MESSAGE,
    QUERY_KIND_RELATION_TARGET,
    RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_RES,
    RESOLVE_KIND_STATE, SYS_FLAG_ONCE_POST, SYS_FLAG_ONCE_PRE, SYS_FLAG_PARALLEL,
    TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TERM_FILTER_WITH, TERM_FILTER_WITHOUT,
};

use crate::backend_types::KratuError;
use crate::mir::{
    MirExpr, MirField, MirModule, MirObserverKind, MirOncePhase, MirQueryAccess, MirQueryChain,
    MirResParam, MirSink, MirSpawn, MirStmt, MirWhenCond, align_up,
};

/// `wasm32` `ModuleDesc` exact byte size (`56 B`, align `4`).
pub(crate) const WASM_MODULE_DESC_SIZE: u32 = 56;
/// `wasm32` `KalpaHostApi` exact byte size (`60 B`, align `4`).
pub(crate) const WASM_HOST_API_SIZE: u32 = 60;

/// Byte offset of `host_ctx` (`4 B`) in `__kalpa_rt` (follows `60 B` `KalpaHostApi`).
pub(crate) const RT_HOST_CTX_OFFSET: u32 = WASM_HOST_API_SIZE;
/// Byte offset of `mod_ctx` (`4 B`) in `__kalpa_rt`.
pub(crate) const RT_MOD_CTX_OFFSET: u32 = RT_HOST_CTX_OFFSET + 4;
/// Byte offset of `handles: [u32; N]` in `__kalpa_rt`.
pub(crate) const RT_HANDLES_OFFSET: u32 = RT_MOD_CTX_OFFSET + 4;

const PREINTERNED_STRINGS: &[&str] = &[
    "kratu_wasm",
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
];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct HandleKey {
    pub(crate) kind: u32,
    pub(crate) name: String,
    pub(crate) expected_hash: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WasmHandlePatch {
    pub(crate) target: SecId,
    pub(crate) byte_offset: u32,
    pub(crate) handle_idx: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct UnitPlan {
    pub(crate) in_state_res_idx: HashMap<String, u32>,
    pub(crate) base_in_states: Vec<String>,
    pub(crate) queries_offset: u32,
    pub(crate) res_offset: u32,
    pub(crate) res_count: u32,
}

pub(crate) struct WasmWhenWrapperPlan {
    pub(crate) sched_idx: usize,
    pub(crate) target_sys_idx: usize,
    pub(crate) cond: MirWhenCond,
    pub(crate) in_state_res_idx: HashMap<String, u32>,
}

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
        let loc = (self.bytes.len() as u32, s.len() as u32);
        self.bytes.extend_from_slice(s.as_bytes());
        self.cache.insert(s.to_owned(), loc);
        loc
    }
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SecId {
    Strs = 0,
    Defaults = 1,
    Fields = 2,
    ReqComps = 3,
    Comps = 4,
    States = 5,
    QTerms = 6,
    Queries = 7,
    Res = 8,
    Systems = 9,
    Observers = 10,
    MdP1 = 11,
    MdP2 = 12,
}

impl SecId {
    const COUNT: usize = 13;
}

#[derive(Default)]
struct SecBuf {
    bytes: Vec<u8>,
    data_relocs: Vec<(u32, SecId, u32)>,
    table_relocs: Vec<(u32, u32)>,
}

impl SecBuf {
    fn len(&self) -> u32 {
        self.bytes.len() as u32
    }
    fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn ptr32(&mut self, sec: SecId, addend: u32) {
        self.data_relocs.push((self.len(), sec, addend));
        self.u32(0);
    }
    fn opt_ptr32(&mut self, target: Option<(SecId, u32)>) {
        match target {
            Some((sec, addend)) => self.ptr32(sec, addend),
            None => self.u32(0),
        }
    }
    fn table_ptr32(&mut self, table_rel_idx: u32) {
        self.table_relocs.push((self.len(), table_rel_idx));
        self.u32(0);
    }
    fn str_view32(&mut self, (off, len): (u32, u32)) {
        self.ptr32(SecId::Strs, off);
        self.u32(len);
    }
    fn opt_str_view32(&mut self, loc: Option<(u32, u32)>) {
        match loc {
            Some(loc) => self.str_view32(loc),
            None => {
                self.u32(0);
                self.u32(0);
            }
        }
    }
    fn patched_handle(
        &mut self,
        target: SecId,
        handle_idx: u32,
        patches: &mut Vec<WasmHandlePatch>,
    ) {
        patches.push(WasmHandlePatch {
            target,
            byte_offset: self.len(),
            handle_idx,
        });
        self.u32(0);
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

/// Planned 32-bit module data prior to final string-pool packing (strings may still be interned
/// during function emission, then [`Self::pack`] freezes the single linear data segment).
pub(crate) struct WasmModuleData {
    pub(crate) handles: Vec<(HandleKey, (u32, u32))>,
    pub(crate) handle_map: HashMap<(u32, String), u32>,
    pub(crate) pre_type_reg_patches: Vec<WasmHandlePatch>,
    pub(crate) post_type_reg_patches: Vec<WasmHandlePatch>,
    pub(crate) has_locals: bool,
    pub(crate) has_runnables: bool,
    pub(crate) sys_plans: Vec<UnitPlan>,
    pub(crate) obs_plans: Vec<UnitPlan>,
    pub(crate) when_wrappers: Vec<WasmWhenWrapperPlan>,
    pub(crate) str_pool: StrPool,
    pub(crate) default_slices: BTreeMap<Vec<u8>, u32>,
    defaults_bytes: Vec<u8>,
    sections: [SecBuf; SecId::COUNT],
    /// Fixed relative offset of `__kalpa_rt` inside the packed data segment (known upfront!).
    pub(crate) rt_off: u32,
    /// Fixed relative offset of `__kalpa_defaults` inside the packed data segment.
    pub(crate) defaults_off: Option<u32>,
    /// Fixed relative offset of `__kalpa_md_p1` inside the packed data segment.
    pub(crate) md_p1_off: Option<u32>,
    /// Fixed relative offset of `__kalpa_md_p2` inside the packed data segment.
    pub(crate) md_p2_off: u32,
    /// Fixed relative base offsets for patchable sections (`ReqComps`, `QTerms`, `Res`, `Systems`, `Observers`).
    sec_offsets: [Option<u32>; SecId::COUNT],
    pub(crate) reloc_flag_off: u32,
}

pub(crate) struct PackedWasmData {
    pub(crate) data_bytes: Vec<u8>,
    pub(crate) data_relocs: Vec<u32>,
    pub(crate) table_relocs: Vec<u32>,
}

impl WasmModuleData {
    /// Plans all 32-bit descriptor tables and freezes every offset *except* `__kalpa_strs`, which
    /// is placed at the tail of the segment by [`Self::pack`] after function codegen completes.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(crate) fn build(
        mir: &MirModule,
        sys_table_indices: &[u32],
        when_table_indices: &[Option<u32>],
        obs_table_indices: &[u32],
    ) -> Result<Self, KratuError> {
        let mut str_pool = StrPool::default();
        for &s in PREINTERNED_STRINGS {
            str_pool.intern(s);
        }

        let mut schemas: HashMap<(u32, String), u64> = HashMap::new();
        for (kind, name, hash) in mir
            .components
            .iter()
            .map(|c| (RESOLVE_KIND_COMP, &c.name, c.schema_hash))
            .chain(
                mir.messages
                    .iter()
                    .map(|m| (RESOLVE_KIND_MSG, &m.name, m.schema_hash)),
            )
            .chain(
                mir.resources
                    .iter()
                    .map(|r| (RESOLVE_KIND_RES, &r.name, r.schema_hash)),
            )
            .chain(
                mir.events
                    .iter()
                    .map(|e| (RESOLVE_KIND_EVENT, &e.name, e.schema_hash)),
            )
        {
            schemas.insert((kind, name.clone()), hash);
        }

        let mut handles: Vec<(HandleKey, (u32, u32))> = Vec::new();
        let mut handle_map: HashMap<(u32, String), u32> = HashMap::new();
        let mut intern_handle = |pool: &mut StrPool, kind: u32, name: &str| -> u32 {
            let map_key = (kind, name.to_owned());
            if let Some(&idx) = handle_map.get(&map_key) {
                return idx;
            }
            let expected_hash = schemas.get(&map_key).copied().unwrap_or(0);
            let idx = handles.len() as u32;
            let str_loc = pool.intern(name);
            handles.push((
                HandleKey {
                    kind,
                    name: name.to_owned(),
                    expected_hash,
                },
                str_loc,
            ));
            handle_map.insert(map_key, idx);
            idx
        };

        let mut default_slices: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
        let mut defaults_bytes: Vec<u8> = Vec::new();
        let mut intern_defaults = |bytes: &[u8]| -> Option<u32> {
            if bytes.is_empty() {
                return None;
            }
            if let Some(&off) = default_slices.get(bytes) {
                return Some(off);
            }
            let aligned = align_up(defaults_bytes.len() as u32, 16) as usize;
            defaults_bytes.resize(aligned, 0);
            let off = defaults_bytes.len() as u32;
            defaults_bytes.extend_from_slice(bytes);
            default_slices.insert(bytes.to_vec(), off);
            Some(off)
        };

        let mut pre_type_reg_patches = Vec::new();
        let mut post_type_reg_patches = Vec::new();
        let mut sections: [SecBuf; SecId::COUNT] = Default::default();

        let mod_name_str = str_pool.intern(&mir.name);
        let (local_comps, local_comp_idx) = collect_local_comps(mir);
        let has_locals = !local_comps.is_empty() || !mir.states.is_empty();
        let sched_entries: Vec<_> = mir.schedules.iter().filter(|s| !s.is_extern_sys).collect();
        let has_runnables = !sched_entries.is_empty() || !mir.observers.is_empty();

        // 1. Components (`48 B`, align 8) & Fields (`32 B`, align 8)
        for lc in &local_comps {
            let first_field_off = sections[SecId::Fields as usize].len();
            let mut semantic_fields = 0u16;
            for f in lc.fields.iter().filter(|f| !f.is_padding) {
                semantic_fields = semantic_fields.saturating_add(1);
                let fname = str_pool.intern(&f.name);
                let fb = &mut sections[SecId::Fields as usize];
                fb.str_view32(fname);
                fb.u64(f.type_hash);
                fb.u32(f.type_tag);
                fb.u32(f.offset);
                fb.u32(f.size);
                fb.u32(f.align);
            }

            let def_off = intern_defaults(lc.default_bytes);
            let first_req_off = sections[SecId::ReqComps as usize].len();
            for req_name in lc.required_comps {
                if let Some(&loc_idx) = local_comp_idx.get(req_name.as_str()) {
                    sections[SecId::ReqComps as usize].u32(LOCAL_COMP_HANDLE_BIT | loc_idx);
                } else {
                    let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_COMP, req_name);
                    sections[SecId::ReqComps as usize].patched_handle(
                        SecId::ReqComps,
                        h_idx,
                        &mut pre_type_reg_patches,
                    );
                }
            }

            let name_loc = str_pool.intern(lc.name);
            let cb = &mut sections[SecId::Comps as usize];
            cb.str_view32(name_loc);
            cb.u64(lc.schema_hash);
            cb.opt_ptr32((semantic_fields > 0).then_some((SecId::Fields, first_field_off)));
            cb.opt_ptr32(def_off.map(|o| (SecId::Defaults, o)));
            cb.opt_ptr32(
                (!lc.required_comps.is_empty()).then_some((SecId::ReqComps, first_req_off)),
            );
            cb.u32(lc.size);
            cb.u32(lc.align.max(1));
            cb.u32(lc.flags);
            cb.u16(semantic_fields);
            cb.u16(lc.required_comps.len() as u16);
            cb.u32(0); // _wasm_pad (48 B)
        }

        // 2. States (`32 B`, align 4)
        for st in &mir.states {
            let name = str_pool.intern(&st.name);
            let (parent_loc, parent_var) = match &st.parent {
                Some((p, v)) => (Some(str_pool.intern(p)), *v),
                None => (None, 0),
            };
            let sb = &mut sections[SecId::States as usize];
            sb.str_view32(name);
            sb.opt_str_view32(parent_loc);
            sb.u32(parent_var);
            sb.u32(st.variants.len() as u32);
            sb.u32(st.default_variant);
            sb.u32(0); // _pad
        }

        // 3. Unit access descriptors (`QueryTermDesc` 8 B, `QueryDesc` 12 B, `ResourceAccessDesc` 8 B)
        let mut emit_unit =
            |queries: &[MirQueryChain], params: &[MirResParam], body: &[MirStmt]| {
                let mut plan = UnitPlan {
                    queries_offset: sections[SecId::Queries as usize].len(),
                    res_offset: sections[SecId::Res as usize].len(),
                    ..UnitPlan::default()
                };
                for q in queries {
                    let first_qt = sections[SecId::QTerms as usize].len();
                    let mut count = 0u32;
                    if let Some(rt) = &q.relation_target {
                        count += 1;
                        let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_REL, &rt.rel_name);
                        let qt = &mut sections[SecId::QTerms as usize];
                        qt.patched_handle(SecId::QTerms, h_idx, &mut post_type_reg_patches);
                        qt.u32(TERM_FILTER_WITH);
                    }
                    for t in q
                        .terms
                        .iter()
                        .filter(|t| t.access != MirQueryAccess::Entity)
                    {
                        count += 1;
                        let rkind = if q.is_message {
                            RESOLVE_KIND_MSG
                        } else if t.is_relation {
                            RESOLVE_KIND_REL
                        } else {
                            RESOLVE_KIND_COMP
                        };
                        let h_idx = intern_handle(&mut str_pool, rkind, &t.comp_name);
                        let qt = &mut sections[SecId::QTerms as usize];
                        qt.patched_handle(SecId::QTerms, h_idx, &mut post_type_reg_patches);
                        qt.u32(query_term_flags(
                            t.access,
                            t.sparse || q.relation_target.is_some(),
                        ));
                    }
                    let qd = &mut sections[SecId::Queries as usize];
                    qd.opt_ptr32((count > 0).then_some((SecId::QTerms, first_qt)));
                    qd.u32(count);
                    qd.u32(if q.is_message {
                        QUERY_KIND_MESSAGE
                    } else if q.relation_target.is_some() {
                        QUERY_KIND_RELATION_TARGET
                    } else {
                        QUERY_KIND_ECS
                    });
                }
                for p in params {
                    let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_RES, &p.res_name);
                    let flags = if p.mutable {
                        COL_FLAG_WRITE | COL_FLAG_READ
                    } else {
                        COL_FLAG_READ
                    };
                    let rb = &mut sections[SecId::Res as usize];
                    rb.patched_handle(SecId::Res, h_idx, &mut post_type_reg_patches);
                    rb.u32(flags);
                    plan.res_count += 1;
                }
                let mut in_states = Vec::new();
                collect_in_states_stmts(body, &mut in_states);
                for st_name in &in_states {
                    plan.in_state_res_idx
                        .insert(st_name.clone(), plan.res_count);
                    let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_STATE, st_name);
                    let rb = &mut sections[SecId::Res as usize];
                    rb.patched_handle(SecId::Res, h_idx, &mut post_type_reg_patches);
                    rb.u32(COL_FLAG_READ);
                    plan.res_count += 1;
                }
                plan.base_in_states = in_states;
                plan
            };

        let sys_plans: Vec<UnitPlan> = mir
            .systems
            .iter()
            .map(|s| emit_unit(&s.queries, &s.params, &s.body))
            .collect();
        let obs_plans: Vec<UnitPlan> = mir
            .observers
            .iter()
            .map(|o| emit_unit(&o.queries, &o.params, &o.body))
            .collect();

        // 4. Collect command handles & struct defaults across all bodies before sizing `__kalpa_rt`.
        for body in mir
            .helper_fns
            .iter()
            .map(|h| h.body.as_slice())
            .chain(mir.systems.iter().map(|s| s.body.as_slice()))
            .chain(mir.observers.iter().map(|o| o.body.as_slice()))
        {
            collect_cmd_assets(
                body,
                &mut |kind, name| {
                    intern_handle(&mut str_pool, kind, name);
                },
                &mut |bytes| {
                    intern_defaults(bytes);
                },
            );
        }

        // 5. SystemDesc (`76 B`, align 4) and ObserverDesc (`48 B`, align 8)
        let sys_idx_by_name: HashMap<&str, usize> = mir
            .systems
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.as_str(), i))
            .collect();
        let mut when_wrappers = Vec::new();
        for (sched_i, sched) in sched_entries.iter().enumerate() {
            let Some(&s_idx) = sys_idx_by_name.get(sched.system.as_str()) else {
                return Err(KratuError::Codegen(format!(
                    "schedule references unknown system `{}`",
                    sched.system
                )));
            };
            let mir_sys = &mir.systems[s_idx];
            let plan = &sys_plans[s_idx];

            let (table_idx, res_offset, res_count) = if let Some(cond) = &sched.when_cond {
                let wt = when_table_indices
                    .get(sched_i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| KratuError::Codegen("missing wasm when wrapper slot".into()))?;
                let mut cond_states = Vec::new();
                cond.collect_in_states(&mut cond_states);
                let extra_states: Vec<String> = cond_states
                    .into_iter()
                    .filter(|s| !plan.in_state_res_idx.contains_key(s))
                    .collect();
                let (ro, rc, map) = if extra_states.is_empty() {
                    (
                        plan.res_offset,
                        plan.res_count,
                        plan.in_state_res_idx.clone(),
                    )
                } else {
                    let ro = sections[SecId::Res as usize].len();
                    let mut rc = 0u32;
                    for p in &mir_sys.params {
                        let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_RES, &p.res_name);
                        let flags = if p.mutable {
                            COL_FLAG_WRITE | COL_FLAG_READ
                        } else {
                            COL_FLAG_READ
                        };
                        let rb = &mut sections[SecId::Res as usize];
                        rb.patched_handle(SecId::Res, h_idx, &mut post_type_reg_patches);
                        rb.u32(flags);
                        rc += 1;
                    }
                    let mut map =
                        HashMap::with_capacity(plan.base_in_states.len() + extra_states.len());
                    for st_name in plan.base_in_states.iter().chain(&extra_states) {
                        map.insert(st_name.clone(), rc);
                        let h_idx = intern_handle(&mut str_pool, RESOLVE_KIND_STATE, st_name);
                        let rb = &mut sections[SecId::Res as usize];
                        rb.patched_handle(SecId::Res, h_idx, &mut post_type_reg_patches);
                        rb.u32(COL_FLAG_READ);
                        rc += 1;
                    }
                    (ro, rc, map)
                };
                when_wrappers.push(WasmWhenWrapperPlan {
                    sched_idx: sched_i,
                    target_sys_idx: s_idx,
                    cond: cond.clone(),
                    in_state_res_idx: map,
                });
                (wt, ro, rc)
            } else {
                (sys_table_indices[s_idx], plan.res_offset, plan.res_count)
            };

            let name = str_pool.intern(&sched.system);
            let sched_name = str_pool.intern(&sched.schedule);
            let set = sched.set_name.as_deref().map(|s| str_pool.intern(s));
            let before = sched.before_set.as_deref().map(|s| str_pool.intern(s));
            let after = sched.after_set.as_deref().map(|s| str_pool.intern(s));

            let s_h = sched
                .schedule_state
                .as_ref()
                .map(|(st, v)| (intern_handle(&mut str_pool, RESOLVE_KIND_STATE, st), *v));
            let w_h = sched
                .when_state
                .as_ref()
                .map(|(st, v)| (intern_handle(&mut str_pool, RESOLVE_KIND_STATE, st), *v));

            let sb = &mut sections[SecId::Systems as usize];
            sb.str_view32(name);
            sb.str_view32(sched_name);
            sb.opt_str_view32(set);
            sb.opt_str_view32(before);
            sb.opt_str_view32(after);
            sb.table_ptr32(table_idx);
            sb.opt_ptr32(
                (!mir_sys.queries.is_empty()).then_some((SecId::Queries, plan.queries_offset)),
            );
            sb.opt_ptr32((res_count > 0).then_some((SecId::Res, res_offset)));

            for st_pair in [s_h, w_h] {
                if let Some((h_idx, var)) = st_pair {
                    sb.patched_handle(SecId::Systems, h_idx, &mut post_type_reg_patches);
                    sb.u32(var);
                } else {
                    sb.u64(0);
                }
            }
            sb.u16(mir_sys.queries.len() as u16);
            sb.u16(res_count as u16);
            let par = if mir_sys.is_par { SYS_FLAG_PARALLEL } else { 0 };
            let once = match sched.once_phase {
                Some(MirOncePhase::Pre) => SYS_FLAG_ONCE_PRE,
                Some(MirOncePhase::Post) => SYS_FLAG_ONCE_POST,
                None => 0,
            };
            sb.u32(par | once);
        }

        for (o_idx, obs) in mir.observers.iter().enumerate() {
            let plan = &obs_plans[o_idx];
            let name = str_pool.intern(&obs.name);
            let (rkind, base_flags) = match obs.kind {
                MirObserverKind::Global | MirObserverKind::Entity => (RESOLVE_KIND_EVENT, 0u32),
                MirObserverKind::OnAdd => (RESOLVE_KIND_COMP, OBS_FLAG_ON_ADD),
                MirObserverKind::OnRemove => (RESOLVE_KIND_COMP, OBS_FLAG_ON_REMOVE),
            };
            let obs_flags = base_flags | if obs.is_template { OBS_FLAG_TEMPLATE } else { 0 };
            let h_idx = intern_handle(&mut str_pool, rkind, &obs.target_name);
            let ob = &mut sections[SecId::Observers as usize];
            ob.str_view32(name);
            ob.patched_handle(SecId::Observers, h_idx, &mut post_type_reg_patches);
            ob.u32(obs.queries.len() as u32);
            ob.u64(0); // target_entity
            ob.table_ptr32(obs_table_indices[o_idx]);
            ob.opt_ptr32(
                (!obs.queries.is_empty()).then_some((SecId::Queries, plan.queries_offset)),
            );
            ob.opt_ptr32((plan.res_count > 0).then_some((SecId::Res, plan.res_offset)));
            ob.u32(plan.res_count);
            ob.u32(obs_flags);
            ob.u32(0); // _wasm_pad (48 B)
        }

        // 6. ModuleDesc (`56 B`, align 4)
        if has_locals {
            let b = &mut sections[SecId::MdP1 as usize];
            write_module_desc32(
                b,
                mod_name_str,
                (local_comps.len() as u32, mir.states.len() as u32, 0, 0),
            );
        }
        {
            let b = &mut sections[SecId::MdP2 as usize];
            write_module_desc32(
                b,
                mod_name_str,
                (0, 0, sched_entries.len() as u32, mir.observers.len() as u32),
            );
        }

        // 7. Assign fixed relative offsets for every section EXCEPT `Strs` (placed at the end by `pack()`).
        let mut cursor = 0u32;
        let reloc_flag_off = cursor;
        cursor += 4;
        cursor = align_up(cursor, 8);
        let rt_off = cursor;
        cursor += RT_HANDLES_OFFSET + (handles.len() as u32) * 4;

        let defaults_off = if !defaults_bytes.is_empty() {
            cursor = align_up(cursor, 16);
            let off = cursor;
            cursor += defaults_bytes.len() as u32;
            Some(off)
        } else {
            None
        };

        let mut sec_offsets: [Option<u32>; SecId::COUNT] = [None; SecId::COUNT];
        sec_offsets[SecId::Defaults as usize] = defaults_off;

        for sid in [
            SecId::Fields,
            SecId::ReqComps,
            SecId::Comps,
            SecId::States,
            SecId::QTerms,
            SecId::Queries,
            SecId::Res,
            SecId::Systems,
            SecId::Observers,
            SecId::MdP1,
            SecId::MdP2,
        ] {
            let len = sections[sid as usize].len();
            if len > 0 {
                cursor = align_up(cursor, 16);
                sec_offsets[sid as usize] = Some(cursor);
                cursor += len;
            }
        }

        Ok(Self {
            handles,
            handle_map,
            pre_type_reg_patches,
            post_type_reg_patches,
            has_locals,
            has_runnables,
            sys_plans,
            obs_plans,
            when_wrappers,
            str_pool,
            default_slices,
            defaults_bytes,
            sections,
            rt_off,
            defaults_off,
            md_p1_off: sec_offsets[SecId::MdP1 as usize],
            md_p2_off: sec_offsets[SecId::MdP2 as usize].unwrap_or(0),
            sec_offsets,
            reloc_flag_off,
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

    pub(crate) fn patch_abs_offset(&self, p: &WasmHandlePatch) -> Option<u32> {
        self.sec_offsets[p.target as usize].map(|base| base + p.byte_offset)
    }

    pub(crate) fn strs_base_off(&self) -> u32 {
        let rt_end = self.rt_off + RT_HANDLES_OFFSET + (self.handles.len() as u32) * 4;
        let mut max_end = rt_end;
        if let Some(doff) = self.defaults_off {
            max_end = max_end.max(doff + self.defaults_bytes.len() as u32);
        }
        for sid in 1..SecId::COUNT {
            if let Some(off) = self.sec_offsets[sid] {
                max_end = max_end.max(off + self.sections[sid].len());
            }
        }
        max_end
    }

    /// Freezes `__kalpa_strs` at the end of the linear-memory image and emits relocation lists.
    pub(crate) fn pack(mut self) -> (PackedWasmData, u32) {
        let rt_end = self.rt_off + RT_HANDLES_OFFSET + (self.handles.len() as u32) * 4;
        let mut max_end = rt_end;
        if let Some(doff) = self.defaults_off {
            max_end = max_end.max(doff + self.defaults_bytes.len() as u32);
        }
        for sid in 1..SecId::COUNT {
            if let Some(off) = self.sec_offsets[sid] {
                max_end = max_end.max(off + self.sections[sid].len());
            }
        }

        let strs_off = max_end;
        self.sec_offsets[SecId::Strs as usize] = Some(strs_off);
        let strs_len = if self.str_pool.bytes.is_empty() {
            1
        } else {
            self.str_pool.bytes.len() as u32
        };
        let total_size = align_up(strs_off + strs_len, 16);

        let mut data_bytes = vec![0u8; total_size as usize];
        if let Some(doff) = self.defaults_off {
            let dst = doff as usize;
            data_bytes[dst..dst + self.defaults_bytes.len()].copy_from_slice(&self.defaults_bytes);
        }
        if self.str_pool.bytes.is_empty() {
            data_bytes[strs_off as usize] = 0;
        } else {
            let dst = strs_off as usize;
            data_bytes[dst..dst + self.str_pool.bytes.len()].copy_from_slice(&self.str_pool.bytes);
        }

        let mut data_relocs = Vec::new();
        let mut table_relocs = Vec::new();

        for sid in 1..SecId::COUNT {
            let Some(base) = self.sec_offsets[sid] else {
                continue;
            };
            let sec = &self.sections[sid];
            let dst = base as usize;
            data_bytes[dst..dst + sec.bytes.len()].copy_from_slice(&sec.bytes);

            for &(rel_off, target_sec, addend) in &sec.data_relocs {
                if let Some(tbase) = self.sec_offsets[target_sec as usize] {
                    let abs_off = base + rel_off;
                    let target_rel = tbase + addend;
                    let idx = abs_off as usize;
                    data_bytes[idx..idx + 4].copy_from_slice(&target_rel.to_le_bytes());
                    data_relocs.push(abs_off);
                }
            }
            for &(rel_off, table_idx) in &sec.table_relocs {
                let abs_off = base + rel_off;
                let idx = abs_off as usize;
                data_bytes[idx..idx + 4].copy_from_slice(&table_idx.to_le_bytes());
                table_relocs.push(abs_off);
            }
        }

        (
            PackedWasmData {
                data_bytes,
                data_relocs,
                table_relocs,
            },
            strs_off,
        )
    }
}

fn write_module_desc32(
    b: &mut SecBuf,
    mod_name: (u32, u32),
    (comp_count, state_count, sys_count, obs_count): (u32, u32, u32, u32),
) {
    b.u32(WASM_MODULE_DESC_SIZE);
    b.u32(ABI_VERSION);
    b.str_view32(mod_name);
    b.opt_ptr32((comp_count > 0).then_some((SecId::Comps, 0)));
    b.u32(comp_count);
    b.u32(state_count);
    b.opt_ptr32((state_count > 0).then_some((SecId::States, 0)));
    b.opt_ptr32((sys_count > 0).then_some((SecId::Systems, 0)));
    b.u32(sys_count);
    b.u32(obs_count);
    b.opt_ptr32((obs_count > 0).then_some((SecId::Observers, 0)));
    b.u32(0); // exports
    b.u32(0); // export_count
}

fn collect_local_comps<'a>(mir: &'a MirModule) -> (Vec<LocalComp<'a>>, HashMap<&'a str, u32>) {
    let mut local_comps = Vec::new();
    let mut local_comp_idx = HashMap::new();

    for c in mir.components.iter().filter(|c| !c.is_extern) {
        local_comp_idx.insert(c.name.as_str(), local_comps.len() as u32);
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
    for r in mir.resources.iter().filter(|r| !r.is_extern) {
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
    for e in mir.events.iter().filter(|e| !e.is_extern) {
        local_comps.push(LocalComp {
            name: &e.name,
            schema_hash: e.schema_hash,
            fields: &e.fields,
            default_bytes: &e.default_bytes,
            required_comps: &[],
            size: e.size,
            align: e.align,
            flags: if e.is_entity_event {
                COMP_FLAG_ENTITY_EVENT
            } else {
                COMP_FLAG_GLOBAL_EVENT
            },
        });
    }
    for m in mir.messages.iter().filter(|m| !m.is_extern) {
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
    (local_comps, local_comp_idx)
}

pub(crate) fn query_term_flags(access: MirQueryAccess, sparse: bool) -> u32 {
    let mut flags = match access {
        MirQueryAccess::Entity => 0,
        MirQueryAccess::Read => COL_FLAG_READ | COL_FLAG_UNTRACKED,
        MirQueryAccess::Write => COL_FLAG_READ | COL_FLAG_WRITE,
        MirQueryAccess::OptRead => COL_FLAG_READ | COL_FLAG_UNTRACKED | COL_FLAG_OPTIONAL,
        MirQueryAccess::OptWrite => COL_FLAG_READ | COL_FLAG_WRITE | COL_FLAG_OPTIONAL,
        MirQueryAccess::With => TERM_FILTER_WITH,
        MirQueryAccess::Without => TERM_FILTER_WITHOUT,
        MirQueryAccess::Changed => TERM_FILTER_CHANGED,
        MirQueryAccess::Added => TERM_FILTER_ADDED,
    };
    if sparse {
        flags |= COL_FLAG_SPARSE;
    }
    flags
}

fn collect_in_states_stmts(stmts: &[MirStmt], out: &mut Vec<String>) {
    walk_stmts(stmts, &mut |item| {
        if let WalkItem::Expr(MirExpr::InState { state, .. }) = item
            && !out.contains(state)
        {
            out.push(state.clone());
        }
    });
}

fn collect_cmd_assets(
    stmts: &[MirStmt],
    on_handle: &mut impl FnMut(u32, &str),
    on_default: &mut impl FnMut(&[u8]),
) {
    walk_stmts(stmts, &mut |item| match item {
        WalkItem::Stmt(s) => match s {
            MirStmt::Spawn(sp) | MirStmt::SpawnBatch { item: sp, .. } => {
                collect_spawn_assets(sp, on_handle, on_default);
            }
            MirStmt::Insert { comps, .. } => {
                for c in comps {
                    on_handle(RESOLVE_KIND_COMP, &c.comp_name);
                    on_default(&c.default_bytes);
                }
            }
            MirStmt::Remove { comps, .. } => {
                for c in comps {
                    on_handle(RESOLVE_KIND_COMP, c);
                }
            }
            MirStmt::SetState { state, .. } => on_handle(RESOLVE_KIND_STATE, state),
            MirStmt::AddRelation { rel, .. } | MirStmt::RemoveRelation { rel, .. } => {
                on_handle(RESOLVE_KIND_REL, rel);
            }
            MirStmt::Trigger { event, .. } => on_handle(RESOLVE_KIND_EVENT, event),
            MirStmt::SendMsg { message, .. } => on_handle(RESOLVE_KIND_MSG, message),
            MirStmt::QueryChain(q) => collect_sink_assets(q, on_handle, on_default),
            _ => {}
        },
        WalkItem::Expr(e) => match e {
            MirExpr::StateHandle(st) => on_handle(RESOLVE_KIND_STATE, st),
            MirExpr::ConstructStruct { default_bytes, .. }
            | MirExpr::TaggedEnumLit { default_bytes, .. } => on_default(default_bytes),
            MirExpr::QueryExpr(q) => collect_sink_assets(q, on_handle, on_default),
            _ => {}
        },
    });
}

fn collect_spawn_assets(
    sp: &MirSpawn,
    on_handle: &mut impl FnMut(u32, &str),
    on_default: &mut impl FnMut(&[u8]),
) {
    for c in &sp.comps {
        on_handle(RESOLVE_KIND_COMP, &c.comp_name);
        on_default(&c.default_bytes);
    }
    for ch in &sp.children {
        collect_spawn_assets(ch, on_handle, on_default);
    }
}

fn collect_sink_assets(
    q: &MirQueryChain,
    on_handle: &mut impl FnMut(u32, &str),
    on_default: &mut impl FnMut(&[u8]),
) {
    match &q.sink {
        MirSink::SpawnBatch { item, .. } => collect_spawn_assets(item, on_handle, on_default),
        MirSink::Trigger { event, .. } => on_handle(RESOLVE_KIND_EVENT, event),
        MirSink::SendMsg { message, .. } => on_handle(RESOLVE_KIND_MSG, message),
        _ => {}
    }
}

enum WalkItem<'a> {
    Stmt(&'a MirStmt),
    Expr(&'a MirExpr),
}

fn walk_stmts<'a, F: FnMut(WalkItem<'a>)>(stmts: &'a [MirStmt], f: &mut F) {
    for s in stmts {
        f(WalkItem::Stmt(s));
        match s {
            MirStmt::Let { expr, .. } | MirStmt::Assign { expr, .. } => walk_expr(expr, f),
            MirStmt::Spawn(sp) => walk_spawn(sp, f),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                walk_expr(start, f);
                walk_expr(end, f);
                walk_spawn(item, f);
            }
            MirStmt::Insert { entity, comps, .. } => {
                walk_expr(entity, f);
                for c in comps {
                    for (_, ex) in &c.field_writes {
                        walk_expr(ex, f);
                    }
                }
            }
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => walk_expr(entity, f),
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                walk_expr(src, f);
                walk_expr(dst, f);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    walk_expr(t, f);
                }
                walk_expr(payload, f);
            }
            MirStmt::SendMsg { payload, .. } => walk_expr(payload, f),
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                walk_expr(expr, f);
                if let Some(eb) = else_body {
                    walk_stmts(eb, f);
                }
            }
            MirStmt::QueryChain(q) => walk_query(q, f),
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    walk_expr(a, f);
                }
            }
            MirStmt::Assert { cond, .. } => walk_expr(cond, f),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_expr(cond, f);
                walk_stmts(then_body, f);
                walk_stmts(else_body, f);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                walk_expr(scrutinee, f);
                for (_, body) in arms {
                    walk_stmts(body, f);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                walk_expr(start, f);
                walk_expr(end, f);
                walk_stmts(body, f);
            }
            MirStmt::Return(Some(e)) => walk_expr(e, f),
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => {}
        }
    }
}

fn walk_spawn<'a, F: FnMut(WalkItem<'a>)>(sp: &'a MirSpawn, f: &mut F) {
    for c in &sp.comps {
        for (_, ex) in &c.field_writes {
            walk_expr(ex, f);
        }
    }
    for ch in &sp.children {
        walk_spawn(ch, f);
    }
}

fn walk_query<'a, F: FnMut(WalkItem<'a>)>(q: &'a MirQueryChain, f: &mut F) {
    if let Some(n) = &q.named_target {
        walk_expr(n, f);
    }
    if let Some(e) = &q.entity_target {
        walk_expr(e, f);
    }
    if let Some(rt) = &q.relation_target {
        walk_expr(&rt.target_expr, f);
    }
    if let Some(fl) = &q.filter {
        walk_expr(fl, f);
    }
    match &q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => walk_stmts(body, f),
        MirSink::SpawnBatch { item, .. } => walk_spawn(item, f),
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                walk_expr(t, f);
            }
            walk_expr(payload, f);
        }
        MirSink::SendMsg { payload, .. } => walk_expr(payload, f),
        MirSink::Reduce { init, expr, .. } => {
            walk_expr(init, f);
            walk_expr(expr, f);
        }
        MirSink::Any { expr } => walk_expr(expr, f),
        MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
    }
}

fn walk_expr<'a, F: FnMut(WalkItem<'a>)>(e: &'a MirExpr, f: &mut F) {
    f(WalkItem::Expr(e));
    match e {
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => walk_expr(base, f),
        MirExpr::Index { base, index, .. } => {
            walk_expr(base, f);
            walk_expr(index, f);
        }
        MirExpr::Binary { lhs, rhs, .. } => {
            walk_expr(lhs, f);
            walk_expr(rhs, f);
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for el in elems {
                walk_expr(el, f);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, ex) in field_writes {
                walk_expr(ex, f);
            }
        }
        MirExpr::FrameTimeWrappedSecs { period, .. } => walk_expr(period, f),
        MirExpr::OptionMethod { expr, default, .. } => {
            walk_expr(expr, f);
            if let Some(d) = default {
                walk_expr(d, f);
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
            walk_expr(cond, f);
            walk_stmts(then_body, f);
            if let Some(v) = then_val {
                walk_expr(v, f);
            }
            walk_stmts(else_body, f);
            if let Some(v) = else_val {
                walk_expr(v, f);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            walk_expr(scrutinee, f);
            for (_, body, val) in arms {
                walk_stmts(body, f);
                if let Some(v) = val {
                    walk_expr(v, f);
                }
            }
        }
        MirExpr::QueryExpr(q) => walk_query(q, f),
        _ => {}
    }
}
