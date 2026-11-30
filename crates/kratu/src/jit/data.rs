//! Static C-ABI descriptor emission, string/default pooling, and `__kalpa_rt` layout.
//!
//! # Intent
//!
//! Serialize every module type, state, query, resource access, system, and observer into
//! read-only/patchable Cranelift data sections *at compile time* so `kalpa_module_init`
//! registers the entire module with zero runtime heap allocation.
//!
//! # How It Delivers
//!
//! When `kalpa_runtime` loads a compiled Kratu module, it calls one exported entry point:
//! `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`. Instead of building
//! Rust `Vec`s at init time, `ModuleData::build` serializes exact `#[repr(C)]` `kalpa_abi`
//! byte tables into Cranelift `DataId` sections, connects parent->child tables via Cranelift
//! relocations (`write_data_addr` / `write_function_addr`), and records 4-byte [`HandlePatch`]
//! offsets for `kalpa_module_init` to fill after calling Slot 1 (`resolve_handle`).
//!
//! ## Runtime State Block (`__kalpa_rt`)
//!
//! Every JIT module owns one writable global section, `__kalpa_rt`:
//!
//! ```text
//! Offset   Size    Field              Written by          Read by
//! ───────  ──────  ─────────────────  ──────────────────  ────────────────────────────
//!   0..104 104 B   slots[0..=12]      kalpa_module_init   Every ABI call (Slots 0..12)
//! 104..112   8 B   host_ctx           kalpa_module_init   Slot 1 & Slot 12 calls
//! 112..120   8 B   mod_ctx            kalpa_module_init   Reserved (zero-heap in Kratu)
//! 120..      4*N   handles[0..N]      kalpa_module_init   CmdBuf builders & StateHandle
//! ```
//!
//! # Constraints & Order of Operations
//!
//! 1. **Pre-interned literals:** Diagnostic and formatting strings (`PREINTERNED_STRINGS`)
//!    enter `__kalpa_strs` first so zero-fault guards always share one pool.
//! - **Two-pass `ModuleDesc` registration:** Systems and observers can query components
//!   declared in the **same** `.kratu` module, which receive host `HandleId`s only after
//!   the type-registration pass runs:
//!   - **Pre-registration (`pre_type_reg_patches`):** Resolve external `required_comps` handles into
//!     `__kalpa_req_comps` (intra-module siblings use `LOCAL_COMP_HANDLE_BIT | local_idx`).
//!   - **Type/State registration (`__kalpa_md_p1`, if local types/states exist):** Register local
//!     components, resources, events, messages, relations, and states via Slot 0 (`register_module`).
//!   - **Resolve + Patch (`post_type_reg_patches`):** Call Slot 1 for every entry in `handles`,
//!     then patch 32-bit `HandleId`s into `__kalpa_qterms`, `__kalpa_res`, `__kalpa_sys`,
//!     and `__kalpa_obs`.
//!   - **System/Observer registration (`__kalpa_md_p2`, if runnables exist or no local types):**
//!     Register systems and observers via Slot 0.
//! 3. **Leaf-before-referrer section order:** `__kalpa_defaults` (16 B aligned) and
//!    `__kalpa_fields` are defined before `__kalpa_comps`, `__kalpa_qterms` before
//!    `__kalpa_queries`, and those before `__kalpa_sys`/`__kalpa_obs`/`__kalpa_md_p*`.
//! 4. **Deferred `__kalpa_strs` definition:** `__kalpa_strs` is **declared** in
//!    [`ModuleData::build`] so descriptors can relocate `StrView.ptr` against it, and
//!    **defined** after function codegen via [`ModuleData::define_strs`] so log/guard
//!    literals share the exact same pool.
//!
//! # Outcomes
//!
//! Produces a [`ModuleData`] plan containing every declared `DataId` and patch list needed
//! by `emit_init_fn`, `cmd.rs`, and `emit.rs`.
//!
//! # Examples
//!
//! ```text
//! Before (Kratu source):
//!   component Speed { v: f32 = 1.0 }
//!   sys tick { query(s: &mut Speed).update(|c| { ... }); }
//!
//! After (planned Cranelift sections):
//!   __kalpa_fields   -> 1 x 40 B FieldDesc ("v", F32, off=0)
//!   __kalpa_defaults -> 16 B-aligned [0, 0, 128, 63] (1.0f32)
//!   __kalpa_comps    -> 1 x 64 B ComponentDesc ("Speed") -> fields, defaults
//!   __kalpa_qterms   -> 1 x 8 B QueryTermDesc (patched HandleId, READ|WRITE)
//!   __kalpa_queries  -> 1 x 16 B QueryDesc (QUERY_KIND_ECS) -> qterms
//!   __kalpa_sys      -> 1 x 128 B SystemDesc ("tick") -> __kalpa_sys_... + queries
//!   __kalpa_md_p1    -> 88 B ModuleDesc (comps=1)
//!   __kalpa_md_p2    -> 88 B ModuleDesc (systems=1)
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::{offset_of, size_of};

use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use kalpa_abi::{
    ABI_VERSION, COL_FLAG_OPTIONAL, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED,
    COL_FLAG_WRITE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RELATION, COMP_FLAG_RESOURCE, ComponentDesc, FieldDesc, KALPA_HOST_API_SLOT_COUNT,
    LOCAL_COMP_HANDLE_BIT, ModuleDesc, OBS_FLAG_ON_ADD, OBS_FLAG_ON_REMOVE, OBS_FLAG_TEMPLATE,
    ObserverDesc,
    QUERY_KIND_ECS, QUERY_KIND_MESSAGE, QUERY_KIND_RELATION_TARGET, QueryDesc, QueryTermDesc,
    RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_RES,
    RESOLVE_KIND_STATE, ResourceAccessDesc, SYS_FLAG_ONCE_POST, SYS_FLAG_ONCE_PRE,
    SYS_FLAG_PARALLEL, StateDesc, StrView, SystemDesc, TERM_FILTER_ADDED, TERM_FILTER_CHANGED,
    TERM_FILTER_WITH, TERM_FILTER_WITHOUT,
};

use super::types::KratuError;
use crate::mir::{
    MirExpr, MirField, MirLValue, MirModule, MirObserver, MirObserverKind, MirOncePhase,
    MirQueryAccess, MirQueryChain, MirResParam, MirScheduleEntry, MirSink, MirSpawn, MirState,
    MirStmt, MirSystem, MirWhenCond, align_up,
};

/// Byte offset of `host_ctx` in `__kalpa_rt` (immediately after 13 × 8 B ABI slot pointers).
pub(crate) const RT_HOST_CTX_OFFSET: i32 = (KALPA_HOST_API_SLOT_COUNT * 8) as i32;
/// Byte offset of `mod_ctx` in `__kalpa_rt`.
pub(crate) const RT_MOD_CTX_OFFSET: i32 = RT_HOST_CTX_OFFSET + 8;
/// Byte offset of `handles: [u32; N]` in `__kalpa_rt`.
pub(crate) const RT_HANDLES_OFFSET: i32 = RT_MOD_CTX_OFFSET + 8;

// Compile-time guard verifying serialized descriptor sizes match `kalpa_abi` exactly.
const _: () = {
    assert!(RT_HOST_CTX_OFFSET == 104 && RT_MOD_CTX_OFFSET == 112 && RT_HANDLES_OFFSET == 120);
    assert!(size_of::<StrView>() == 16 && offset_of!(StrView, len) == 8);
    assert!(size_of::<FieldDesc>() == 40 && size_of::<ComponentDesc>() == 64);
    assert!(size_of::<StateDesc>() == 48 && size_of::<QueryTermDesc>() == 8);
    assert!(size_of::<QueryDesc>() == 16 && size_of::<ResourceAccessDesc>() == 8);
    assert!(size_of::<SystemDesc>() == 128 && size_of::<ObserverDesc>() == 64);
    assert!(size_of::<ModuleDesc>() == 88);
};

/// Diagnostic and formatting literals pre-interned into `__kalpa_strs` for zero-fault guards
/// and the 512 B stack log formatter.
const PREINTERNED_STRINGS: &[&str] = &[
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
];

/// Unique key identifying a host-resolved `HandleId` cached in `__kalpa_rt.handles`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct HandleKey {
    pub(crate) kind: u32,
    pub(crate) name: String,
    pub(crate) expected_hash: u64,
}

/// 4-byte `HandleId` patch applied by `kalpa_module_init` after calling Slot 1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HandlePatch {
    pub(crate) target: PatchTarget,
    pub(crate) byte_offset: u32,
    pub(crate) handle_idx: u32,
}

/// Writable descriptor tables whose 4-byte `HandleId` fields are patched at init time.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PatchTarget {
    ReqComps,
    QueryTerms,
    ResAccess,
    Systems,
    Observers,
}

/// Per-system / per-observer descriptor offsets and synthetic `InState` resource indices.
///
/// Each distinct `in_state(S::V)` in a system/observer appends a synthetic read-only
/// [`ResourceAccessDesc`] for `S` so Bevy's `FilteredAccessSet` tracks the state read.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnitPlan {
    pub(crate) in_state_res_idx: HashMap<String, u32>,
    pub(crate) base_in_states: Vec<String>,
    pub(crate) queries_offset: u32,
    pub(crate) res_offset: u32,
    pub(crate) res_count: u32,
}

/// Planned per-schedule-entry `when` boolean guard wrapper function.
pub(crate) struct WhenWrapperPlan {
    pub(crate) func_id: FuncId,
    pub(crate) target_sys_idx: usize,
    pub(crate) cond: MirWhenCond,
    pub(crate) in_state_res_idx: HashMap<String, u32>,
    pub(crate) label: String,
}

/// Complete planned static data layout and declared Cranelift `DataId`s for a [`MirModule`].
pub(crate) struct ModuleData {
    pub(crate) rt_data: DataId,
    pub(crate) strs_data: DataId,
    pub(crate) hkeys_data: Option<DataId>,
    pub(crate) patches_data: Option<DataId>,
    pub(crate) types_desc_data: Option<DataId>,
    pub(crate) runnables_desc_data: DataId,
    pub(crate) pre_handle_count: u32,
    pub(crate) total_handle_count: u32,
    pub(crate) pre_patch_count: u32,
    pub(crate) total_patch_count: u32,
    pub(crate) handle_map: HashMap<(u32, String), u32>,
    pub(crate) has_locals: bool,
    pub(crate) has_runnables: bool,
    pub(crate) sys_plans: Vec<UnitPlan>,
    pub(crate) obs_plans: Vec<UnitPlan>,
    pub(crate) when_wrappers: Vec<WhenWrapperPlan>,
    pub(crate) str_pool: StrPool,
    pub(crate) defaults_data: Option<DataId>,
    pub(crate) default_slices: BTreeMap<Vec<u8>, u32>,
}

/// Deduplicated UTF-8 string pool emitted into a single read-only `__kalpa_strs` section.
///
/// Descriptors (`ComponentDesc`, `FieldDesc`, `SystemDesc`) and runtime Slot 12 log calls
/// share byte slices inside this single section without null-terminator overhead.
#[derive(Default)]
pub(crate) struct StrPool {
    /// Raw concatenated UTF-8 bytes emitted into `__kalpa_strs`.
    pub(crate) bytes: Vec<u8>,
    cache: HashMap<String, (u32, u32)>,
}

impl StrPool {
    /// Interns `s` and returns its `(byte_offset, byte_len)` slice within `__kalpa_strs`.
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

/// Logical data section symbols indexed into a dense `[Option<DataId>; RelocSym::COUNT]` table.
#[repr(usize)]
#[derive(Clone, Copy, Debug)]
enum RelocSym {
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
}

impl RelocSym {
    const COUNT: usize = 11;
}

/// Lookup table mapping each [`RelocSym`] slot to its defined Cranelift `DataId`.
type SymTable = [Option<DataId>; RelocSym::COUNT];

/// Sequential little-endian byte writer + Cranelift relocation accumulator.
///
/// Pushing fields in exact `#[repr(C)]` declaration order keeps every 8-byte pointer
/// relocation paired with its zeroed placeholder slot and eliminates manual offset math.
#[derive(Default)]
struct DataBuf {
    bytes: Vec<u8>,
    data_relocs: Vec<(u32, RelocSym, i64)>,
    func_relocs: Vec<(u32, FuncId)>,
}

impl DataBuf {
    /// Current serialized byte length (also the byte offset of the next appended field).
    fn len(&self) -> u32 {
        self.bytes.len() as u32
    }

    /// Appends a little-endian `u16`.
    fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a little-endian `u32`.
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    /// Reserves an 8-byte pointer slot and records a Cranelift data relocation to `sym + addend`.
    fn ptr(&mut self, sym: RelocSym, addend: u32) {
        self.data_relocs.push((self.len(), sym, i64::from(addend)));
        self.u64(0);
    }

    /// Appends either a relocated pointer or a null `0_u64` pointer.
    fn opt_ptr(&mut self, target: Option<(RelocSym, u32)>) {
        match target {
            Some((sym, addend)) => self.ptr(sym, addend),
            None => self.u64(0),
        }
    }

    /// Reserves an 8-byte slot and records a Cranelift function-pointer relocation.
    fn func_ptr(&mut self, func: FuncId) {
        self.func_relocs.push((self.len(), func));
        self.u64(0);
    }

    /// Serializes a 16-byte `kalpa_abi::StrView` (`ptr` relocated into `__kalpa_strs`, plus `len`).
    fn str_view(&mut self, (off, len): (u32, u32)) {
        self.ptr(RelocSym::Strs, off);
        self.u64(u64::from(len));
    }

    /// Serializes an optional `StrView` (zeroed `(null, 0)` when `None`).
    fn opt_str_view(&mut self, loc: Option<(u32, u32)>) {
        match loc {
            Some(loc) => self.str_view(loc),
            None => {
                self.u64(0);
                self.u64(0);
            }
        }
    }

    /// Reserves a 4-byte `HandleId` slot and records a [`HandlePatch`] for `kalpa_module_init`.
    fn patched_handle(
        &mut self,
        target: PatchTarget,
        handle_idx: u32,
        patches: &mut Vec<HandlePatch>,
    ) {
        patches.push(HandlePatch {
            target,
            byte_offset: self.len(),
            handle_idx,
        });
        self.u32(0);
    }

    /// Declares and defines this buffer as a local Cranelift data object with all relocations applied.
    fn define<M: Module>(
        self,
        module: &mut M,
        name: &str,
        writable: bool,
        align: u64,
        syms: &SymTable,
    ) -> Result<DataId, KratuError> {
        let id = module.declare_data(name, Linkage::Local, writable, false)?;
        let mut desc = DataDescription::new();
        desc.set_align(align);
        desc.define(self.bytes.into_boxed_slice());
        for (offset, sym, addend) in self.data_relocs {
            if let Some(target_id) = syms[sym as usize] {
                let gv = module.declare_data_in_data(target_id, &mut desc);
                desc.write_data_addr(offset, gv, addend);
            }
        }
        for (offset, func) in self.func_relocs {
            let fref = module.declare_func_in_data(func, &mut desc);
            desc.write_function_addr(offset, fref);
        }
        module.define_data(id, &desc)?;
        Ok(id)
    }
}

/// Uniform view over any module-defined type registered as a 64 B [`ComponentDesc`].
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

/// Stateful serializer holding all descriptor buffers, interned assets, and handle patches.
#[derive(Default)]
struct ModulePlanner {
    str_pool: StrPool,
    handles: Vec<(HandleKey, (u32, u32))>,
    handle_map: HashMap<(u32, String), u32>,
    default_slices: BTreeMap<Vec<u8>, u32>,
    defaults_bytes: Vec<u8>,
    schemas: HashMap<(u32, String), u64>,
    pre_type_reg_patches: Vec<HandlePatch>,
    post_type_reg_patches: Vec<HandlePatch>,
    fields: DataBuf,
    req_comps: DataBuf,
    comps: DataBuf,
    states: DataBuf,
    qterms: DataBuf,
    queries: DataBuf,
    res: DataBuf,
    systems: DataBuf,
    observers: DataBuf,
}

impl ModulePlanner {
    /// Seeds a planner with pre-interned diagnostic literals and schema hashes from `mir`.
    fn from_mir(mir: &MirModule) -> Self {
        let mut planner = Self::default();
        for &s in PREINTERNED_STRINGS {
            planner.str_pool.intern(s);
        }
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
            planner.schemas.insert((kind, name.clone()), hash);
        }
        planner
    }

    /// Interns `s` into the shared `__kalpa_strs` pool.
    fn intern_str(&mut self, s: &str) -> (u32, u32) {
        self.str_pool.intern(s)
    }

    /// Deduplicates a `(resolve_kind, name)` handle lookup slot in `__kalpa_rt.handles`.
    fn intern_handle(&mut self, kind: u32, name: &str) -> u32 {
        let map_key = (kind, name.to_owned());
        if let Some(&idx) = self.handle_map.get(&map_key) {
            return idx;
        }
        let expected_hash = self.schemas.get(&map_key).copied().unwrap_or(0);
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

    /// Deduplicates a default-value byte image inside `__kalpa_defaults` aligned to 16 B.
    fn intern_defaults(&mut self, bytes: &[u8]) -> Option<u32> {
        if bytes.is_empty() {
            return None;
        }
        if let Some(&off) = self.default_slices.get(bytes) {
            return Some(off);
        }
        // Align every default image to 16 B so SIMD / 16 B-aligned structs copy cleanly.
        let aligned = align_up(self.defaults_bytes.len() as u32, 16) as usize;
        self.defaults_bytes.resize(aligned, 0);
        let off = self.defaults_bytes.len() as u32;
        self.defaults_bytes.extend_from_slice(bytes);
        self.default_slices.insert(bytes.to_vec(), off);
        Some(off)
    }

    /// Serializes one 64 B [`ComponentDesc`] plus its child 40 B [`FieldDesc`] and 4 B
    /// `required_comps` entries.
    fn emit_component(&mut self, lc: &LocalComp<'_>, local_comp_idx: &HashMap<&str, u32>) {
        let first_field_off = self.fields.len();
        let mut semantic_fields = 0u16;
        for f in lc.fields.iter().filter(|f| !f.is_padding) {
            semantic_fields = semantic_fields.saturating_add(1);
            let fname = self.intern_str(&f.name);
            // FieldDesc (40 B): name (16), type_hash (8), type_tag (4), offset (4), size (4), align (4)
            self.fields.str_view(fname);
            self.fields.u64(f.type_hash);
            self.fields.u32(f.type_tag);
            self.fields.u32(f.offset);
            self.fields.u32(f.size);
            self.fields.u32(f.align);
        }

        let def_off = self.intern_defaults(lc.default_bytes);
        let first_req_off = self.req_comps.len();
        for req_name in lc.required_comps {
            if let Some(&loc_idx) = local_comp_idx.get(req_name.as_str()) {
                self.req_comps.u32(LOCAL_COMP_HANDLE_BIT | loc_idx);
            } else {
                let h_idx = self.intern_handle(RESOLVE_KIND_COMP, req_name);
                self.req_comps.patched_handle(
                    PatchTarget::ReqComps,
                    h_idx,
                    &mut self.pre_type_reg_patches,
                );
            }
        }

        // ComponentDesc (64 B)
        let name_loc = self.intern_str(lc.name);
        self.comps.str_view(name_loc);
        self.comps.u64(lc.schema_hash);
        self.comps
            .opt_ptr((semantic_fields > 0).then_some((RelocSym::Fields, first_field_off)));
        self.comps.opt_ptr(def_off.map(|o| (RelocSym::Defaults, o)));
        self.comps.opt_ptr(
            (!lc.required_comps.is_empty()).then_some((RelocSym::ReqComps, first_req_off)),
        );
        self.comps.u32(lc.size);
        self.comps.u32(lc.align.max(1));
        self.comps.u32(lc.flags);
        self.comps.u16(semantic_fields);
        self.comps.u16(lc.required_comps.len() as u16);
    }

    /// Serializes one 48 B [`StateDesc`].
    fn emit_state(&mut self, st: &MirState) {
        let name = self.intern_str(&st.name);
        let (parent_loc, parent_var) = match &st.parent {
            Some((p, v)) => (Some(self.intern_str(p)), *v),
            None => (None, 0),
        };
        self.states.str_view(name);
        self.states.opt_str_view(parent_loc);
        self.states.u32(parent_var);
        self.states.u32(st.variants.len() as u32);
        self.states.u32(st.default_variant);
        self.states.u32(0); // _pad
    }

    /// Serializes one system or observer's queries, resources, and synthetic `InState` entries.
    fn emit_unit_access(
        &mut self,
        queries: &[MirQueryChain],
        params: &[MirResParam],
        body: &[MirStmt],
    ) -> UnitPlan {
        let mut plan = UnitPlan {
            queries_offset: self.queries.len(),
            res_offset: self.res.len(),
            ..UnitPlan::default()
        };

        for q in queries {
            let first_qt = self.qterms.len();
            let mut count = 0u32;
            if let Some(rt) = &q.relation_target {
                count += 1;
                let h_idx = self.intern_handle(RESOLVE_KIND_REL, &rt.rel_name);
                self.qterms.patched_handle(
                    PatchTarget::QueryTerms,
                    h_idx,
                    &mut self.post_type_reg_patches,
                );
                self.qterms.u32(TERM_FILTER_WITH);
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
                let h_idx = self.intern_handle(rkind, &t.comp_name);
                // QueryTermDesc (8 B)
                self.qterms.patched_handle(
                    PatchTarget::QueryTerms,
                    h_idx,
                    &mut self.post_type_reg_patches,
                );
                self.qterms.u32(query_term_flags(
                    t.access,
                    t.sparse || q.relation_target.is_some(),
                ));
            }
            // QueryDesc (16 B)
            self.queries
                .opt_ptr((count > 0).then_some((RelocSym::QTerms, first_qt)));
            self.queries.u32(count);
            self.queries.u32(if q.is_message {
                QUERY_KIND_MESSAGE
            } else if q.relation_target.is_some() {
                QUERY_KIND_RELATION_TARGET
            } else {
                QUERY_KIND_ECS
            });
        }

        for p in params {
            let h_idx = self.intern_handle(RESOLVE_KIND_RES, &p.res_name);
            let flags = if p.mutable {
                COL_FLAG_WRITE | COL_FLAG_READ
            } else {
                COL_FLAG_READ
            };
            self.res.patched_handle(
                PatchTarget::ResAccess,
                h_idx,
                &mut self.post_type_reg_patches,
            );
            self.res.u32(flags);
            plan.res_count += 1;
        }

        let mut in_states = Vec::new();
        collect_in_states_stmts(body, &mut in_states);
        for st_name in &in_states {
            plan.in_state_res_idx
                .insert(st_name.clone(), plan.res_count);
            let h_idx = self.intern_handle(RESOLVE_KIND_STATE, st_name);
            self.res.patched_handle(
                PatchTarget::ResAccess,
                h_idx,
                &mut self.post_type_reg_patches,
            );
            self.res.u32(COL_FLAG_READ);
            plan.res_count += 1;
        }
        plan.base_in_states = in_states;

        plan
    }

    /// Emits an extended `ResourceAccessDesc[]` slice for a `when` wrapper when `cond` references
    /// states beyond `base_plan.base_in_states`, keeping indices `0..base_plan.res_count` identical.
    fn extend_when_resources(
        &mut self,
        mir_sys: &MirSystem,
        base_plan: &UnitPlan,
        cond: &MirWhenCond,
    ) -> (u32, u32, HashMap<String, u32>) {
        let mut cond_states = Vec::new();
        cond.collect_in_states(&mut cond_states);
        let extra_states: Vec<String> = cond_states
            .into_iter()
            .filter(|s| !base_plan.in_state_res_idx.contains_key(s))
            .collect();
        if extra_states.is_empty() {
            return (
                base_plan.res_offset,
                base_plan.res_count,
                base_plan.in_state_res_idx.clone(),
            );
        }

        let res_offset = self.res.len();
        let mut res_count = 0u32;
        for p in &mir_sys.params {
            let h_idx = self.intern_handle(RESOLVE_KIND_RES, &p.res_name);
            let flags = if p.mutable {
                COL_FLAG_WRITE | COL_FLAG_READ
            } else {
                COL_FLAG_READ
            };
            self.res.patched_handle(
                PatchTarget::ResAccess,
                h_idx,
                &mut self.post_type_reg_patches,
            );
            self.res.u32(flags);
            res_count += 1;
        }
        let mut map = HashMap::with_capacity(base_plan.base_in_states.len() + extra_states.len());
        for st_name in base_plan.base_in_states.iter().chain(&extra_states) {
            map.insert(st_name.clone(), res_count);
            let h_idx = self.intern_handle(RESOLVE_KIND_STATE, st_name);
            self.res.patched_handle(
                PatchTarget::ResAccess,
                h_idx,
                &mut self.post_type_reg_patches,
            );
            self.res.u32(COL_FLAG_READ);
            res_count += 1;
        }
        (res_offset, res_count, map)
    }

    /// Serializes one 128 B [`SystemDesc`].
    fn emit_system(
        &mut self,
        sched: &MirScheduleEntry,
        mir_sys: &MirSystem,
        queries_offset: u32,
        res_offset: u32,
        res_count: u32,
        entry_fn: FuncId,
    ) {
        let name = self.intern_str(&sched.system);
        let sched_name = self.intern_str(&sched.schedule);
        let set = sched.set_name.as_deref().map(|s| self.intern_str(s));
        let before = sched.before_set.as_deref().map(|s| self.intern_str(s));
        let after = sched.after_set.as_deref().map(|s| self.intern_str(s));

        self.systems.str_view(name);
        self.systems.str_view(sched_name);
        self.systems.opt_str_view(set);
        self.systems.opt_str_view(before);
        self.systems.opt_str_view(after);
        self.systems.func_ptr(entry_fn);
        self.systems
            .opt_ptr((!mir_sys.queries.is_empty()).then_some((RelocSym::Queries, queries_offset)));
        self.systems
            .opt_ptr((res_count > 0).then_some((RelocSym::Res, res_offset)));

        for state_pair in [&sched.schedule_state, &sched.when_state] {
            if let Some((st, var)) = state_pair {
                let h_idx = self.intern_handle(RESOLVE_KIND_STATE, st);
                self.systems.patched_handle(
                    PatchTarget::Systems,
                    h_idx,
                    &mut self.post_type_reg_patches,
                );
                self.systems.u32(*var);
            } else {
                self.systems.u64(0);
            }
        }

        self.systems.u16(mir_sys.queries.len() as u16);
        self.systems.u16(res_count as u16);
        let par = if mir_sys.is_par { SYS_FLAG_PARALLEL } else { 0 };
        let once = match sched.once_phase {
            Some(MirOncePhase::Pre) => SYS_FLAG_ONCE_PRE,
            Some(MirOncePhase::Post) => SYS_FLAG_ONCE_POST,
            None => 0,
        };
        self.systems.u32(par | once);
    }

    /// Serializes one 64 B [`ObserverDesc`].
    fn emit_observer(&mut self, obs: &MirObserver, plan: &UnitPlan, entry_fn: FuncId) {
        let name = self.intern_str(&obs.name);
        let (rkind, base_flags) = match obs.kind {
            MirObserverKind::Global | MirObserverKind::Entity => (RESOLVE_KIND_EVENT, 0u32),
            MirObserverKind::OnAdd => (RESOLVE_KIND_COMP, OBS_FLAG_ON_ADD),
            MirObserverKind::OnRemove => (RESOLVE_KIND_COMP, OBS_FLAG_ON_REMOVE),
        };
        let obs_flags = base_flags | if obs.is_template { OBS_FLAG_TEMPLATE } else { 0 };
        let h_idx = self.intern_handle(rkind, &obs.target_name);

        self.observers.str_view(name);
        self.observers.patched_handle(
            PatchTarget::Observers,
            h_idx,
            &mut self.post_type_reg_patches,
        );
        self.observers.u32(obs.queries.len() as u32);
        self.observers.u64(0); // target_entity
        self.observers.func_ptr(entry_fn);
        self.observers
            .opt_ptr((!obs.queries.is_empty()).then_some((RelocSym::Queries, plan.queries_offset)));
        self.observers
            .opt_ptr((plan.res_count > 0).then_some((RelocSym::Res, plan.res_offset)));
        self.observers.u32(plan.res_count);
        self.observers.u32(obs_flags);
    }

    /// Interns all component handles and default byte images referenced by a `MirSpawn` tree.
    fn collect_spawn_assets(&mut self, sp: &MirSpawn) {
        for c in &sp.comps {
            self.intern_handle(RESOLVE_KIND_COMP, &c.comp_name);
            self.intern_defaults(&c.default_bytes);
        }
        for ch in &sp.children {
            self.collect_spawn_assets(ch);
        }
    }

    /// Interns handles/defaults required by a query chain's terminal sink.
    fn collect_query_sink_assets(&mut self, q: &MirQueryChain) {
        match &q.sink {
            MirSink::SpawnBatch { item, .. } => self.collect_spawn_assets(item),
            MirSink::Trigger { event, .. } => {
                self.intern_handle(RESOLVE_KIND_EVENT, event);
            }
            MirSink::SendMsg { message, .. } => {
                self.intern_handle(RESOLVE_KIND_MSG, message);
            }
            _ => {}
        }
    }

    /// Walks a function/system/observer body to pre-intern every command handle,
    /// `StateHandle`, and `ConstructStruct` default image before `__kalpa_rt` is sized.
    fn collect_cmd_assets(&mut self, stmts: &[MirStmt]) {
        walk_stmts(stmts, &mut |item| match item {
            WalkItem::Stmt(s) => match s {
                MirStmt::Spawn(sp) | MirStmt::SpawnBatch { item: sp, .. } => {
                    self.collect_spawn_assets(sp);
                }
                MirStmt::Insert { comps, .. } => {
                    for c in comps {
                        self.intern_handle(RESOLVE_KIND_COMP, &c.comp_name);
                        self.intern_defaults(&c.default_bytes);
                    }
                }
                MirStmt::Remove { comps, .. } => {
                    for c in comps {
                        self.intern_handle(RESOLVE_KIND_COMP, c);
                    }
                }
                MirStmt::SetState { state, .. } => {
                    self.intern_handle(RESOLVE_KIND_STATE, state);
                }
                MirStmt::AddRelation { rel, .. } | MirStmt::RemoveRelation { rel, .. } => {
                    self.intern_handle(RESOLVE_KIND_REL, rel);
                }
                MirStmt::Trigger { event, .. } => {
                    self.intern_handle(RESOLVE_KIND_EVENT, event);
                }
                MirStmt::SendMsg { message, .. } => {
                    self.intern_handle(RESOLVE_KIND_MSG, message);
                }
                MirStmt::QueryChain(q) => self.collect_query_sink_assets(q),
                _ => {}
            },
            WalkItem::Expr(e) => match e {
                MirExpr::StateHandle(st) => {
                    self.intern_handle(RESOLVE_KIND_STATE, st);
                }
                MirExpr::ConstructStruct { default_bytes, .. } => {
                    self.intern_defaults(default_bytes);
                }
                MirExpr::QueryExpr(q) => self.collect_query_sink_assets(q),
                _ => {}
            },
            WalkItem::LValue(_) => {}
        });
    }
}

impl ModuleData {
    /// Plans and emits all static ABI descriptor sections (except `__kalpa_strs`, which is
    /// declared here and defined after codegen via [`Self::define_strs`]).
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(crate) fn build<M: Module>(
        module: &mut M,
        mir: &MirModule,
        sys_funcs: &[FuncId],
        when_funcs: &[Option<FuncId>],
        obs_funcs: &[FuncId],
    ) -> Result<Self, KratuError> {
        let mut p = ModulePlanner::from_mir(mir);
        let mod_name_str = p.intern_str(&mir.name);
        let (local_comps, local_comp_idx) = collect_local_comps(mir);

        let has_locals = !local_comps.is_empty() || !mir.states.is_empty();
        let sched_entries: Vec<_> = mir.schedules.iter().filter(|s| !s.is_extern_sys).collect();
        let has_runnables = !sched_entries.is_empty() || !mir.observers.is_empty();

        // 1. Type/state descriptors: ComponentDesc[] (+ FieldDesc[], req_comps[]) and StateDesc[].
        for lc in &local_comps {
            p.emit_component(lc, &local_comp_idx);
        }
        let pre_handle_count = p.handles.len() as u32;
        for st in &mir.states {
            p.emit_state(st);
        }

        // 2. Per-system & per-observer QueryDesc[], QueryTermDesc[], ResourceAccessDesc[].
        let sys_plans: Vec<UnitPlan> = mir
            .systems
            .iter()
            .map(|s| p.emit_unit_access(&s.queries, &s.params, &s.body))
            .collect();
        let obs_plans: Vec<UnitPlan> = mir
            .observers
            .iter()
            .map(|o| p.emit_unit_access(&o.queries, &o.params, &o.body))
            .collect();

        // 3. Intern all command handles & struct default byte images across all bodies.
        for body in mir
            .helper_fns
            .iter()
            .map(|h| h.body.as_slice())
            .chain(mir.systems.iter().map(|s| s.body.as_slice()))
            .chain(mir.observers.iter().map(|o| o.body.as_slice()))
        {
            p.collect_cmd_assets(body);
        }

        // 4. Runnable descriptors: SystemDesc[] and ObserverDesc[].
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
            let base_plan = &sys_plans[s_idx];
            let (entry_fn, res_offset, res_count) = if let Some(cond) = &sched.when_cond {
                let wf_id = when_funcs
                    .get(sched_i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| KratuError::Codegen("missing when wrapper FuncId".into()))?;
                let (ro, rc, in_state_res_idx) = p.extend_when_resources(mir_sys, base_plan, cond);
                when_wrappers.push(WhenWrapperPlan {
                    func_id: wf_id,
                    target_sys_idx: s_idx,
                    cond: cond.clone(),
                    in_state_res_idx,
                    label: format!("when_guard_{sched_i}_{}", sched.system),
                });
                (wf_id, ro, rc)
            } else {
                (sys_funcs[s_idx], base_plan.res_offset, base_plan.res_count)
            };
            p.emit_system(
                sched,
                mir_sys,
                base_plan.queries_offset,
                res_offset,
                res_count,
                entry_fn,
            );
        }
        for (o_idx, obs) in mir.observers.iter().enumerate() {
            p.emit_observer(obs, &obs_plans[o_idx], obs_funcs[o_idx]);
        }

        // 5. Define Cranelift data sections in strict leaf-before-referrer dependency order.
        let rt_size = RT_HANDLES_OFFSET as usize + p.handles.len() * 4;
        let rt_data = define_zero_data(module, "__kalpa_rt", true, 8, rt_size)?;
        let strs_data = module.declare_data("__kalpa_strs", Linkage::Local, false, false)?;

        let mut syms: SymTable = [None; RelocSym::COUNT];
        syms[RelocSym::Strs as usize] = Some(strs_data);

        let defaults_buf = DataBuf {
            bytes: p.defaults_bytes,
            ..DataBuf::default()
        };
        let sections = [
            (
                RelocSym::Defaults,
                "__kalpa_defaults",
                false,
                16,
                defaults_buf,
            ),
            (RelocSym::Fields, "__kalpa_fields", false, 8, p.fields),
            (
                RelocSym::ReqComps,
                "__kalpa_req_comps",
                true,
                4,
                p.req_comps,
            ),
            (RelocSym::Comps, "__kalpa_comps", false, 8, p.comps),
            (RelocSym::States, "__kalpa_states", false, 8, p.states),
            (RelocSym::QTerms, "__kalpa_qterms", true, 4, p.qterms),
            (RelocSym::Queries, "__kalpa_queries", false, 8, p.queries),
            (RelocSym::Res, "__kalpa_res", true, 4, p.res),
            (RelocSym::Systems, "__kalpa_sys", true, 8, p.systems),
            (RelocSym::Observers, "__kalpa_obs", true, 8, p.observers),
        ];
        for (sym, name, writable, align, buf) in sections {
            if !buf.bytes.is_empty() {
                syms[sym as usize] = Some(buf.define(module, name, writable, align, &syms)?);
            }
        }

        let mut hkeys_buf = DataBuf::default();
        for (hkey, (soff, slen)) in &p.handles {
            hkeys_buf.u32(hkey.kind);
            hkeys_buf.u32(*slen);
            hkeys_buf.ptr(RelocSym::Strs, *soff);
            hkeys_buf.u64(hkey.expected_hash);
        }
        let hkeys_data = (!hkeys_buf.bytes.is_empty())
            .then(|| hkeys_buf.define(module, "__kalpa_hkeys", false, 8, &syms))
            .transpose()?;

        let mut patches_buf = DataBuf::default();
        for hp in p
            .pre_type_reg_patches
            .iter()
            .chain(p.post_type_reg_patches.iter())
        {
            let target_sym = match hp.target {
                PatchTarget::ReqComps => RelocSym::ReqComps,
                PatchTarget::QueryTerms => RelocSym::QTerms,
                PatchTarget::ResAccess => RelocSym::Res,
                PatchTarget::Systems => RelocSym::Systems,
                PatchTarget::Observers => RelocSym::Observers,
            };
            patches_buf.ptr(target_sym, hp.byte_offset);
            patches_buf.u32(hp.handle_idx);
            patches_buf.u32(0);
        }
        let patches_data = (!patches_buf.bytes.is_empty())
            .then(|| patches_buf.define(module, "__kalpa_patches", false, 8, &syms))
            .transpose()?;

        let types_desc_data = if has_locals {
            Some(define_module_desc(
                module,
                "__kalpa_md_p1",
                mod_name_str,
                (local_comps.len() as u32, mir.states.len() as u32, 0, 0),
                &syms,
            )?)
        } else {
            None
        };
        let runnables_desc_data = define_module_desc(
            module,
            "__kalpa_md_p2",
            mod_name_str,
            (0, 0, sched_entries.len() as u32, mir.observers.len() as u32),
            &syms,
        )?;

        let pre_patch_count = p.pre_type_reg_patches.len() as u32;
        let total_patch_count =
            (p.pre_type_reg_patches.len() + p.post_type_reg_patches.len()) as u32;
        let total_handle_count = p.handles.len() as u32;

        Ok(Self {
            rt_data,
            strs_data,
            hkeys_data,
            patches_data,
            types_desc_data,
            runnables_desc_data,
            pre_handle_count,
            total_handle_count,
            pre_patch_count,
            total_patch_count,
            handle_map: p.handle_map,
            has_locals,
            has_runnables,
            sys_plans,
            obs_plans,
            when_wrappers,
            str_pool: p.str_pool,
            defaults_data: syms[RelocSym::Defaults as usize],
            default_slices: p.default_slices,
        })
    }

    /// Returns the index in `__kalpa_rt.handles` for a previously interned `(kind, name)`.
    pub(crate) fn handle_index(&self, kind: u32, name: &str) -> Result<u32, KratuError> {
        self.handle_map
            .get(&(kind, name.to_owned()))
            .copied()
            .ok_or_else(|| {
                KratuError::Codegen(format!("unregistered handle `{name}` (kind={kind})"))
            })
    }

    /// Finalizes the shared read-only `__kalpa_strs` section after codegen finishes.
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

/// Collects all module-local components, resources, events, messages, and relations into
/// a uniform `LocalComp` slice for type-registration `ComponentDesc` emission.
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

/// Serializes an 88 B top-level [`ModuleDesc`] for type or system/observer registration.
fn define_module_desc<M: Module>(
    module: &mut M,
    name: &str,
    mod_name: (u32, u32),
    (comp_count, state_count, sys_count, obs_count): (u32, u32, u32, u32),
    syms: &SymTable,
) -> Result<DataId, KratuError> {
    let mut buf = DataBuf::default();
    buf.u32(size_of::<ModuleDesc>() as u32);
    buf.u32(ABI_VERSION);
    buf.str_view(mod_name);
    buf.opt_ptr((comp_count > 0).then_some((RelocSym::Comps, 0)));
    buf.u32(comp_count);
    buf.u32(state_count);
    buf.opt_ptr((state_count > 0).then_some((RelocSym::States, 0)));
    buf.opt_ptr((sys_count > 0).then_some((RelocSym::Systems, 0)));
    buf.u32(sys_count);
    buf.u32(obs_count);
    buf.opt_ptr((obs_count > 0).then_some((RelocSym::Observers, 0)));
    buf.u64(0); // exports
    buf.u32(0); // export_count
    buf.u32(0); // _pad
    buf.define(module, name, false, 8, syms)
}

/// Declares and zero-initializes a fixed-size Cranelift data section (used for `__kalpa_rt`).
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

/// Maps a [`MirQueryAccess`] + `sparse` flag to `kalpa_abi`'s `QueryTermDesc.flags`.
///
/// Read-only terms set `COL_FLAG_UNTRACKED`; write terms omit it so `ColView.changed_ticks`
/// is populated for selective per-row change stamping.
pub(crate) fn query_term_flags(access: MirQueryAccess, sparse: bool) -> u32 {
    let mut flags = match access {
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
        flags |= COL_FLAG_SPARSE;
    }
    flags
}

// --- MIR Tree Walkers (`InState` & Command Asset Discovery) ---

/// Collects every distinct state name queried via `MirExpr::InState` anywhere in `stmts`
/// (including nested queries, expressions, and l-value index expressions).
pub(crate) fn collect_in_states_stmts(stmts: &[MirStmt], out: &mut Vec<String>) {
    walk_stmts(stmts, &mut |item| {
        if let WalkItem::Expr(MirExpr::InState { state, .. }) = item
            && !out.contains(state)
        {
            out.push(state.clone());
        }
    });
}

/// Collects outer local variable names, `EventTarget`, and `EventPayload` usages
/// referenced anywhere inside a Slot 2 query chain (for minimal `user_data` captures).
pub(crate) fn collect_query_captured_locals(
    chain: &MirQueryChain,
) -> (HashSet<String>, bool, bool) {
    let mut names = HashSet::new();
    let mut uses_evt_target = false;
    let mut uses_evt_payload = false;
    walk_query(chain, &mut |item| match item {
        WalkItem::Expr(MirExpr::Local { name, .. })
        | WalkItem::LValue(MirLValue::Local { name, .. }) => {
            names.insert(name.clone());
        }
        WalkItem::Expr(MirExpr::EventTarget) => uses_evt_target = true,
        WalkItem::Expr(MirExpr::EventPayload(_)) => uses_evt_payload = true,
        _ => {}
    });
    (names, uses_evt_target, uses_evt_payload)
}

/// Collects sorted `res_idx` values for any `OpaqueResource` reads inside `chain`.
pub(crate) fn collect_query_opaque_res(chain: &MirQueryChain) -> Vec<u32> {
    let mut ids = std::collections::BTreeSet::new();
    walk_query(chain, &mut |item| {
        if let WalkItem::Expr(MirExpr::ResRead {
            res_idx,
            ty: crate::mir::MirType::OpaqueResource(_),
        }) = item
        {
            ids.insert(*res_idx);
        }
    });
    ids.into_iter().collect()
}

/// Node yielded by the generic MIR statement/expression tree walker.
enum WalkItem<'a> {
    Stmt(&'a MirStmt),
    Expr(&'a MirExpr),
    LValue(&'a MirLValue),
}

/// Visits every statement and nested expression inside `stmts` in pre-order.
fn walk_stmts(stmts: &[MirStmt], cb: &mut dyn FnMut(WalkItem<'_>)) {
    for s in stmts {
        cb(WalkItem::Stmt(s));
        match s {
            MirStmt::Let { expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::SendMsg { payload: expr, .. } => walk_expr(expr, cb),
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                walk_expr(expr, cb);
                if let Some(eb) = else_body {
                    walk_stmts(eb, cb);
                }
            }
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
            MirStmt::Insert { entity, comps, .. } => {
                walk_expr(entity, cb);
                for (_, ex) in comps.iter().flat_map(|c| &c.field_writes) {
                    walk_expr(ex, cb);
                }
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
            MirStmt::QueryChain(q) => walk_query(q, cb),
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    walk_expr(a, cb);
                }
            }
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
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => {}
        }
    }
}

/// Visits nested l-value index expressions.
fn walk_lvalue(lv: &MirLValue, cb: &mut dyn FnMut(WalkItem<'_>)) {
    cb(WalkItem::LValue(lv));
    match lv {
        MirLValue::Field { base, .. } => walk_lvalue(base, cb),
        MirLValue::Index { base, index, .. } => {
            walk_lvalue(base, cb);
            walk_expr(index, cb);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

/// Visits all field-initializer expressions in a `MirSpawn` tree.
fn walk_spawn_exprs(sp: &MirSpawn, cb: &mut dyn FnMut(WalkItem<'_>)) {
    for (_, ex) in sp.comps.iter().flat_map(|c| &c.field_writes) {
        walk_expr(ex, cb);
    }
    for ch in &sp.children {
        walk_spawn_exprs(ch, cb);
    }
}

/// Visits expressions inside a `MirQueryChain` (targets, filter, and sink bodies).
fn walk_query(q: &MirQueryChain, cb: &mut dyn FnMut(WalkItem<'_>)) {
    for opt in [&q.named_target, &q.entity_target, &q.filter]
        .into_iter()
        .flatten()
        .chain(q.relation_target.as_ref().map(|rt| &rt.target_expr))
    {
        walk_expr(opt, cb);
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
        MirSink::SendMsg { payload, .. } | MirSink::Any { expr: payload } => walk_expr(payload, cb),
        MirSink::Reduce { init, expr, .. } => {
            walk_expr(init, cb);
            walk_expr(expr, cb);
        }
        MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
    }
}

/// Visits an expression and all of its child sub-expressions/statements recursively.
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
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for a in elems {
                walk_expr(a, cb);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, ex) in field_writes {
                walk_expr(ex, cb);
            }
        }
        MirExpr::FrameTimeWrappedSecs { period, .. } => walk_expr(period, cb),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{MirComponent, MirType};

    /// Verifies `ModulePlanner` serializes exact `40 B FieldDesc`, `64 B ComponentDesc`,
    /// `48 B StateDesc`, and `4 B` `required_comps` patch offsets matching `kalpa_abi`.
    #[test]
    fn data_buf_serializes_exact_abi_record_sizes() {
        let fields = vec![MirField {
            name: "x".into(),
            type_hash: 0x1234,
            type_tag: 9,
            ty: MirType::F32,
            offset: 0,
            size: 4,
            align: 4,
            is_padding: false,
        }];
        let mut planner = ModulePlanner::from_mir(&MirModule {
            name: "test".into(),
            components: vec![MirComponent {
                name: "Vel".into(),
                is_extern: false,
                size: 4,
                align: 4,
                flags: 0,
                schema_hash: 1,
                fields: fields.clone(),
                default_bytes: vec![0; 4],
                required_comps: vec![],
                enum_variants: None,
                tagged_variants: None,
                immutable: false,
            }],
            ..MirModule::default()
        });
        let lc = LocalComp {
            name: "Vel",
            schema_hash: 0xABCD,
            fields: &fields,
            default_bytes: &[0; 4],
            required_comps: &["Transform".into()],
            size: 4,
            align: 4,
            flags: 0,
        };
        planner.emit_component(&lc, &HashMap::new());
        assert_eq!(planner.fields.len() as usize, size_of::<FieldDesc>());
        assert_eq!(planner.comps.len() as usize, size_of::<ComponentDesc>());
        assert_eq!(planner.req_comps.len(), 4);
        assert_eq!(planner.pre_type_reg_patches.len(), 1);

        planner.emit_state(&MirState {
            name: "TurnStep".into(),
            parent: Some(("Root".into(), 1)),
            variants: vec!["A".into(), "B".into()],
            default_variant: 0,
        });
        assert_eq!(planner.states.len() as usize, size_of::<StateDesc>());
    }
}
