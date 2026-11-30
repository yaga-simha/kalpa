//! Module loading, shadow-copied `.cdylib` lifecycle, custom Bevy `System`, `ModLifecycleFlush`,
//! and permanent `OncePre`/`OncePost` anchors.
//!
//! # Intent
//!
//! Manage the full runtime lifecycle of loaded `.cdylib` and Cranelift JIT modules—integrating
//! dynamic guest systems into Bevy's parallel scheduler (`FilteredAccessSet`), hot-swapping code
//! pointers with zero schedule rebuilds when topology is unchanged, and enforcing safe-point
//! reclamation so executable pages and `ModHeap` slabs are never freed while in use.
//!
//! # How It Delivers
//!
//! - **Custom Bevy `System` ([`KalpaDynamicSystem`]):** Declares exact read/write/with/without
//!   `FilteredAccessSet` bounds in `System::initialize`, calls `entry_ptr` in `run_unsafe`, and
//!   replays collected `OwnedCmdSlab`s in `apply_deferred`.
//! - **Unified loader ([`run_module_init_and_commit`]):** Runs `kalpa_module_init` for both
//!   shadow-copied `.cdylib`s (`load_native_dll_impl`) and Cranelift JIT modules, rolling back on
//!   any failure.
//! - **Fast in-place hot-swap (`hot_swap_same_topology`):** When `SystemTopologyKey` lists match,
//!   swaps `Arc<AtomicPtr<()>>` function pointers in place without touching Bevy `Schedule`s.
//!
//! # Constraints & Order of Operations
//!
//! 1. **Leased-schedule guard ([`is_lifecycle_safe_now`]):** Direct loads fail with
//!    `ModLoadError::ScheduleLeased` unless `leased <= {ModLifecycleFlush, Main}` (and never while
//!    `Main` is running outside `ModLifecycleFlush`). Unloads called while leased are queued in
//!    `PendingModLifecycleOps` and drained at `ModLifecycleFlush` (after `Last`).
//! 2. **RAII init pointer safety:** `InitRegistryGuard` guarantees `HostCtxData::registry_during_init`
//!    returns to null on scope exit.
//! 3. **Pending `OnceQueues` purge:** In-place hot-swaps purge queued `OnceEntry` items referencing
//!    the old backend *before* freeing old executable code pages.
//! 4. **Mandatory 3-step eviction order (`evict_module_with_preserved_exports`):**
//!    - Step 1: Disarm systems, observers, state-transition systems, `OnceQueues`, and non-reexported
//!      Slot 11 functions, and remove `KalpaModSet(mod_id)` from all 6 dynamic schedules.
//!    - Step 2: Drop `ModCtxData` (`ModHeap` frees all host slabs in O(1)) and `HostCtxData`.
//!    - Step 3: Free executable pages (`ModuleBackend::free` -> `drop(Library)` + remove shadow file,
//!      or `unsafe { jit.free_memory() }`).
//!
//! # Outcomes
//!
//! - Unchanged-topology edits preserve `ModId`, entity state, and Bevy's compiled schedule graph.
//! - Topology-changing reloads of an already-started module suppress duplicate `Startup` runs.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - Opening native dynamic libraries and resolving `kalpa_module_init` via `libloading`.
//! - Invoking guest `ModuleInitFn` and `SystemEntryFn` pointers, and transmuting `SystemEntryFn`
//!   through `AtomicPtr<()>` for lock-free in-place hot-swap.
//! - Implementing Bevy's `System::run_unsafe` over `UnsafeWorldCell` (disjointness proved in
//!   `System::initialize` via `FilteredAccessSet`).
//! - Calling `cranelift_jit::JITModule::free_memory()` once all code pointers are disarmed.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Enqueue a one-shot hook and trigger all module `once` entries on demand:
//! world.enqueue_once_fn("Update", OncePhase::Pre, my_once_fn);
//! let count = world.trigger_once_systems();
//! ```

use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use bevy::app::{App, FixedUpdate, Last, Main, PostUpdate, PreUpdate, Startup, Update};
use bevy::ecs::change_detection::{CheckChangeTicks, Tick};
use bevy::ecs::component::ComponentId;
use bevy::ecs::query::{FilteredAccess, FilteredAccessSet};
use bevy::ecs::schedule::{
    InternedScheduleLabel, IntoScheduleConfigs, Schedule, ScheduleCleanupPolicy, ScheduleLabel,
    Schedules, SystemSet,
};
use bevy::ecs::system::{RunSystemError, System, SystemAccess, SystemStateFlags};
use bevy::ecs::world::DeferredWorld;
use bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy::prelude::{ChildOf, Children, Resource, World};
use bevy::utils::prelude::DebugName;
use kalpa_abi::{
    COL_FLAG_OPTIONAL, COL_FLAG_WRITE, EntityBits, HandleId, KalpaResult, OBS_FLAG_ON_ADD,
    OBS_FLAG_ON_REMOVE, QUERY_KIND_MESSAGE, QUERY_KIND_RELATION_TARGET, SYS_FLAG_ONCE_POST,
    SYS_FLAG_ONCE_PRE, SystemEntryFn, TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TERM_FILTER_WITH,
    TERM_FILTER_WITHOUT,
};
use parking_lot::Mutex;

use super::chunk_push::{
    CompiledQuery, CompiledResAccess, OwnedCmdSlab, SharedSysData, WorkerScratch,
};
use super::cmd_replay::{
    CachedReplayContext, PendingDebugGizmos, flush_pending_gizmos_system, replay_cmd_slabs,
    replay_cmd_slabs_slice,
};
use super::host_api::{
    HOST_API, HostCtxData, LoadCtxData, ModCtxData, StagedModule, StagedObserver, StagedSystem,
};
use super::mod_heap::ModHeap;
use super::registry::{DynamicMessageQueues, KalpaHostRegistry, RelationEdges};
#[cfg(not(target_arch = "wasm32"))]
use super::{KALPA_MODULE_INIT_SYMBOL, ModuleInitFn};
use crate::states::DynamicStates;
use crate::types::{
    ExternalSetRegistry, KalpaDynamicSet, KalpaRegistryRevision, ModId, ModLifecycleFlush,
    ModLoadError, OncePhase, OnceSystemInfo, ScheduleControl, SystemControlEntry,
};
use kalpa_abi::{HostCtx, KalpaHostApi, LoadCtx, ModCtx};

/// Monotonic generator for [`ModId`] handles.
static NEXT_MOD_ID: AtomicU64 = AtomicU64::new(1);
/// Monotonic sequence suffix for shadow-copied `.dylib`/`.so`/`.dll` temp filenames.
#[cfg(not(target_arch = "wasm32"))]
static NEXT_SHADOW_SEQ: AtomicU64 = AtomicU64::new(1);

/// Canonical list of Bevy schedules that host dynamic Kalpa systems and `OncePre`/`OncePost` anchors.
const DYNAMIC_SCHEDULES: [&str; 6] = [
    "Startup",
    "PreUpdate",
    "Update",
    "FixedUpdate",
    "PostUpdate",
    "Last",
];

/// Maps a schedule string to its canonical `'static` name (defaulting unknown names to `"Update"`).
fn intern_schedule_name(schedule: &str) -> &'static str {
    match schedule {
        "Startup" => "Startup",
        "PreUpdate" => "PreUpdate",
        "FixedUpdate" => "FixedUpdate",
        "PostUpdate" => "PostUpdate",
        "Last" => "Last",
        _ => "Update",
    }
}

/// Maps a schedule name to Bevy's [`InternedScheduleLabel`].
fn intern_schedule_label(schedule: &str) -> InternedScheduleLabel {
    match schedule {
        "Startup" => Startup.intern(),
        "PreUpdate" => PreUpdate.intern(),
        "FixedUpdate" => FixedUpdate.intern(),
        "PostUpdate" => PostUpdate.intern(),
        "Last" => Last.intern(),
        _ => Update.intern(),
    }
}

/// Returns `true` for state-transition hook schedules (`"OnEnter"` / `"OnExit"`).
fn is_state_transition(schedule: &str) -> bool {
    schedule == "OnEnter" || schedule == "OnExit"
}

/// Extracts `OncePhase` from `SystemDesc.flags`, or `None` for normal repeating systems.
fn once_phase_of(flags: u32) -> Option<OncePhase> {
    if (flags & SYS_FLAG_ONCE_PRE) != 0 {
        Some(OncePhase::Pre)
    } else if (flags & SYS_FLAG_ONCE_POST) != 0 {
        Some(OncePhase::Post)
    } else {
        None
    }
}

/// Returns `true` if `sys` installs into one of the 6 repeating dynamic Bevy schedules.
fn is_scheduled_system(sys: &StagedSystem) -> bool {
    once_phase_of(sys.flags).is_none() && !is_state_transition(&sys.schedule_name)
}

/// Converts a [`SystemEntryFn`] function pointer into `*mut ()` for lock-free `AtomicPtr` storage.
#[inline]
fn entry_fn_to_ptr(entry: SystemEntryFn) -> *mut () {
    (entry as *const ()).cast_mut()
}

/// Reconstructs a [`SystemEntryFn`] previously stored via [`entry_fn_to_ptr`].
///
/// # Safety
/// - `ptr` MUST be a non-null pointer originally produced by [`entry_fn_to_ptr`] whose backing
///   module (`Library` or `JITModule`) is still live.
#[inline]
unsafe fn ptr_to_entry_fn(ptr: *mut ()) -> SystemEntryFn {
    // SAFETY: Caller guarantees `ptr` came from `entry_fn_to_ptr` and points to live code.
    unsafe { core::mem::transmute::<*mut (), SystemEntryFn>(ptr) }
}

/// Internal `SystemSet` tagging all systems owned by a specific [`ModId`] for clean unload.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KalpaModSet(ModId);

/// Internal named `SystemSet` bridging `SystemDesc.set_name` / `before_set` / `after_set`.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct KalpaNamedSet(String);

/// Compiled observer record stored in [`KalpaRuntimeState`].
///
/// Immutable string/query/resource metadata is reference-counted so cloning matched observers into
/// a reusable replay buffer allocates zero heap memory.
#[derive(Clone)]
pub(crate) struct CompiledObserver {
    pub(crate) mod_id: ModId,
    /// Original 0-based index in the owning module's `ModuleDesc.observers` (`None` for cloned
    /// per-entity bindings created by `CmdOpcode::Observe`).
    pub(crate) module_observer_idx: Option<u32>,
    pub(crate) mod_name: Arc<str>,
    pub(crate) name: Arc<str>,
    pub(crate) event_handle: HandleId,
    pub(crate) target_entity: EntityBits,
    pub(crate) entry_fn: kalpa_abi::ObserverEntryFn,
    pub(crate) queries: Arc<[CompiledQuery]>,
    pub(crate) resources: Arc<[CompiledResAccess]>,
    pub(crate) flags: u32,
    pub(crate) active: bool,
    pub(crate) faulted: Arc<AtomicBool>,
}

/// Converts a staged [`StagedObserver`] into a live `Arc<CompiledObserver>` bound to `mod_id`.
fn compile_observer(
    mod_id: ModId,
    module_observer_idx: u32,
    mod_name: &str,
    obs: StagedObserver,
    faulted: &Arc<AtomicBool>,
) -> Arc<CompiledObserver> {
    Arc::new(CompiledObserver {
        mod_id,
        module_observer_idx: Some(module_observer_idx),
        mod_name: Arc::from(mod_name),
        name: Arc::from(obs.name),
        event_handle: obs.event_handle,
        target_entity: obs.target_entity,
        entry_fn: obs.entry_fn,
        queries: Arc::from(obs.queries),
        resources: Arc::from(obs.resources),
        flags: obs.flags,
        active: (obs.flags & kalpa_abi::OBS_FLAG_TEMPLATE) == 0
            && (obs.target_entity == EntityBits::INVALID
                || (obs.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) != 0),
        faulted: Arc::clone(faulted),
    })
}

/// Stored `OnEnter`/`OnExit` system record dispatched during `StateTransition`.
struct StateTransitionSystem {
    mod_id: ModId,
    name: String,
    schedule_name: String,
    state_handle: HandleId,
    state_variant: u32,
    entry_fn: SystemEntryFn,
    queries: Vec<CompiledQuery>,
    resources: Vec<CompiledResAccess>,
    enabled: Arc<AtomicBool>,
    faulted: Arc<AtomicBool>,
}

/// Backing executable code container for a loaded module.
pub(crate) enum ModuleBackend {
    #[cfg(not(target_arch = "wasm32"))]
    Native {
        lib: libloading::Library,
        shadow_path: PathBuf,
    },
    #[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
    Jit(Box<Mutex<cranelift_jit::JITModule>>),
    #[cfg(target_arch = "wasm32")]
    Wasm(Box<super::wasm_loader::WasmModuleHandle>),
    #[cfg(test)]
    Dummy,
}

impl ModuleBackend {
    /// Releases the module's executable pages and cleans up any shadow-copied DLL on disk.
    ///
    /// Must only be called as Step 3 of eviction—strictly after disarming all references and
    /// dropping `ModHeap`.
    pub(crate) fn free(self) {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native { lib, shadow_path } => {
                drop(lib);
                let _ = std::fs::remove_file(shadow_path);
            }
            #[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
            Self::Jit(jit) => {
                // SAFETY: Caller has disarmed all dynamic systems, observers, state systems,
                // exports, and `OnceQueues` referencing `jit`, and dropped `ModHeap` first.
                unsafe { jit.into_inner().free_memory() };
            }
            #[cfg(target_arch = "wasm32")]
            Self::Wasm(handle) => {
                handle.free();
            }
            #[cfg(test)]
            Self::Dummy => {}
        }
    }
}

/// Stored one-shot system record with full query, resource, and fault state.
#[derive(Clone)]
pub(crate) struct OnceEntry {
    pub(crate) mod_id: Option<ModId>,
    pub(crate) mod_name: String,
    pub(crate) sys_name: String,
    pub(crate) schedule_name: String,
    pub(crate) phase: OncePhase,
    pub(crate) entry_fn: SystemEntryFn,
    pub(crate) queries: Vec<CompiledQuery>,
    pub(crate) resources: Vec<CompiledResAccess>,
    pub(crate) faulted: Arc<AtomicBool>,
}

/// Builds an [`OnceEntry`] for a `once(pre)`/`once(post)` or deferred `Startup` invocation.
fn build_once_entry(
    mod_id: Option<ModId>,
    mod_name: &str,
    sys: &StagedSystem,
    schedule_name: String,
    phase: OncePhase,
    faulted: &Arc<AtomicBool>,
) -> OnceEntry {
    OnceEntry {
        mod_id,
        mod_name: mod_name.to_owned(),
        sys_name: sys.name.clone(),
        schedule_name,
        phase,
        entry_fn: sys.entry_fn,
        queries: sys.queries.clone(),
        resources: sys.resources.clone(),
        faulted: Arc::clone(faulted),
    }
}

/// Live loaded native `.cdylib` or Kratu JIT module owned by [`KalpaRuntimeState`].
struct LoadedModule {
    id: ModId,
    name: String,
    systems_topology: Vec<SystemTopologyKey>,
    shared_entries: Vec<Arc<AtomicPtr<()>>>,
    once_systems: Vec<OnceEntry>,
    exported_handles: Vec<HandleId>,
    faulted: Arc<AtomicBool>,
    mod_ctx: Option<Box<ModCtxData>>,
    host_ctx: Option<Box<HostCtxData>>,
    backend: Option<ModuleBackend>,
}

/// Comparable structural signature of a scheduled system used to detect zero-rebuild hot-swaps.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SystemTopologyKey {
    name: String,
    schedule_name: String,
    set_name: String,
    before_set: String,
    after_set: String,
    queries: Vec<CompiledQuery>,
    resources: Vec<CompiledResAccess>,
    schedule_state_handle: HandleId,
    schedule_state_variant: u32,
    when_state_handle: HandleId,
    when_state_variant: u32,
    flags: u32,
}

impl SystemTopologyKey {
    /// Extracts the structural key from a staged system (excluding the volatile `entry_fn` address).
    fn from_staged(s: &StagedSystem) -> Self {
        Self {
            name: s.name.clone(),
            schedule_name: s.schedule_name.clone(),
            set_name: s.set_name.clone(),
            before_set: s.before_set.clone(),
            after_set: s.after_set.clone(),
            queries: s.queries.clone(),
            resources: s.resources.clone(),
            schedule_state_handle: s.schedule_state_handle,
            schedule_state_variant: s.schedule_state_variant,
            when_state_handle: s.when_state_handle,
            when_state_variant: s.when_state_variant,
            flags: s.flags,
        }
    }
}

/// Dense handle threshold for O(1) observer-by-event lookup before falling back to linear scan.
const DENSE_OBSERVER_EVENT_CAP: usize = 4096;

/// Host resource holding active modules, dynamic observers, state-transition systems, and startup batching.
#[derive(Resource, Default)]
pub(crate) struct KalpaRuntimeState {
    modules: Vec<LoadedModule>,
    observers: Vec<Arc<CompiledObserver>>,
    observers_by_event: Vec<Vec<Arc<CompiledObserver>>>,
    overflow_observers: Vec<Arc<CompiledObserver>>,
    has_on_add_observers: bool,
    has_on_remove_observers: bool,
    has_entity_observers: bool,
    state_systems: Vec<Arc<StateTransitionSystem>>,
    reusable_state_candidates: Vec<Arc<StateTransitionSystem>>,
    reusable_one_shot_slab: OwnedCmdSlab,
    reusable_one_shot_scratch: WorkerScratch,
    reusable_one_shot_slabs: Vec<OwnedCmdSlab>,
    startup_ran: bool,
    #[cfg(feature = "kratu-jit")]
    defer_startup: bool,
    #[cfg(feature = "kratu-jit")]
    pending_batch_startups: Vec<OnceEntry>,
}

impl KalpaRuntimeState {
    /// Recomputes lifecycle/entity observer flags and the dense `observers_by_event` lookup index.
    pub(crate) fn recompute_observer_flags(&mut self) {
        self.has_on_add_observers = false;
        self.has_on_remove_observers = false;
        self.has_entity_observers = false;
        for bucket in &mut self.observers_by_event {
            bucket.clear();
        }
        self.overflow_observers.clear();

        self.reusable_one_shot_scratch.clear_query_cache();
        for o in &self.observers {
            if !o.active {
                continue;
            }
            if (o.flags & OBS_FLAG_ON_ADD) != 0 {
                self.has_on_add_observers = true;
            }
            if (o.flags & OBS_FLAG_ON_REMOVE) != 0 {
                self.has_on_remove_observers = true;
            }
            if o.target_entity != EntityBits::INVALID {
                self.has_entity_observers = true;
            }
            let idx = o.event_handle.0 as usize;
            if idx < DENSE_OBSERVER_EVENT_CAP {
                if self.observers_by_event.len() <= idx {
                    self.observers_by_event.resize_with(idx + 1, Vec::new);
                }
                self.observers_by_event[idx].push(Arc::clone(o));
            } else {
                self.overflow_observers.push(Arc::clone(o));
            }
        }
    }

    /// Returns `true` if any active observer is registered for `flag` (`OBS_FLAG_ON_ADD` / `OBS_FLAG_ON_REMOVE`).
    #[inline]
    pub(crate) fn has_lifecycle_observers(&self, flag: u32) -> bool {
        if flag == OBS_FLAG_ON_ADD {
            self.has_on_add_observers
        } else if flag == OBS_FLAG_ON_REMOVE {
            self.has_on_remove_observers
        } else {
            !self.observers.is_empty()
        }
    }

    /// Returns `true` if any active observer is bound to a specific entity target.
    #[inline]
    pub(crate) fn has_entity_observers(&self) -> bool {
        self.has_entity_observers
    }

    /// Appends all active, non-faulted observers matching `(event_handle, required_flag, target_bits)`
    /// into `out` without allocating when `out` already has capacity.
    #[inline]
    pub(crate) fn matching_observers_into(
        &self,
        event_handle: HandleId,
        required_flag: u32,
        target_bits: EntityBits,
        out: &mut Vec<Arc<CompiledObserver>>,
    ) {
        out.clear();
        let idx = event_handle.0 as usize;
        let candidates: &[Arc<CompiledObserver>] = if idx < DENSE_OBSERVER_EVENT_CAP {
            match self.observers_by_event.get(idx) {
                Some(bucket) => bucket.as_slice(),
                None => return,
            }
        } else {
            self.overflow_observers.as_slice()
        };
        for o in candidates {
            if (idx < DENSE_OBSERVER_EVENT_CAP || o.event_handle == event_handle)
                && ((required_flag == 0 && (o.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) == 0)
                    || (required_flag != 0 && (o.flags & required_flag) != 0))
                && (o.target_entity == EntityBits::INVALID || o.target_entity == target_bits)
                && !o.faulted.load(Ordering::Relaxed)
            {
                out.push(Arc::clone(o));
            }
        }
    }

    /// Appends ONLY active entity-targeted event observers whose `target_entity == target_bits`
    /// into `out` (used on ancestor bubbling hops so global observers do not double-fire).
    #[inline]
    pub(crate) fn matching_entity_observers_into(
        &self,
        event_handle: HandleId,
        target_bits: EntityBits,
        out: &mut Vec<Arc<CompiledObserver>>,
    ) {
        out.clear();
        if target_bits == EntityBits::INVALID {
            return;
        }
        let idx = event_handle.0 as usize;
        let candidates: &[Arc<CompiledObserver>] = if idx < DENSE_OBSERVER_EVENT_CAP {
            match self.observers_by_event.get(idx) {
                Some(bucket) => bucket.as_slice(),
                None => return,
            }
        } else {
            self.overflow_observers.as_slice()
        };
        for o in candidates {
            if (idx < DENSE_OBSERVER_EVENT_CAP || o.event_handle == event_handle)
                && (o.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) == 0
                && o.target_entity == target_bits
                && !o.faulted.load(Ordering::Relaxed)
            {
                out.push(Arc::clone(o));
            }
        }
    }

    /// Binds a module-local observer template (`CmdOpcode::Observe`) to `target` without
    /// corrupting other modules' indices or detaching previously observed entities.
    pub(crate) fn attach_observer_index(
        &mut self,
        mod_id: Option<ModId>,
        observer_idx: u32,
        target: EntityBits,
    ) {
        let template_pos = match mod_id {
            Some(mid) => self
                .observers
                .iter()
                .position(|o| o.mod_id == mid && o.module_observer_idx == Some(observer_idx)),
            None => self
                .observers
                .iter()
                .position(|o| o.module_observer_idx == Some(observer_idx))
                .or_else(|| {
                    ((observer_idx as usize) < self.observers.len())
                        .then_some(observer_idx as usize)
                }),
        };
        let Some(pos) = template_pos else {
            return;
        };
        if target == EntityBits::INVALID {
            let obs = Arc::make_mut(&mut self.observers[pos]);
            obs.target_entity = EntityBits::INVALID;
            obs.flags &= !kalpa_abi::OBS_FLAG_TEMPLATE;
            obs.active = true;
        } else {
            let template = (*self.observers[pos]).clone();
            let bound_flags = template.flags & !kalpa_abi::OBS_FLAG_TEMPLATE;
            let already_bound = self.observers.iter().any(|o| {
                o.active
                    && o.mod_id == template.mod_id
                    && o.target_entity == target
                    && o.event_handle == template.event_handle
                    && o.flags == bound_flags
                    && o.name == template.name
            });
            if !already_bound {
                let mut bound = template;
                bound.module_observer_idx = None;
                bound.target_entity = target;
                bound.flags = bound_flags;
                bound.active = true;
                self.observers.push(Arc::new(bound));
            }
        }
        self.recompute_observer_flags();
    }

    /// Removes active entity-targeted observer bindings targeting `target` when `target` is despawned.
    /// Returns `true` if any observer was removed.
    pub(crate) fn prune_entity_observers(&mut self, target: EntityBits) -> bool {
        if !self.has_entity_observers || target == EntityBits::INVALID {
            return false;
        }
        let before = self.observers.len();
        self.observers
            .retain(|o| !(o.active && o.target_entity == target));
        if self.observers.len() != before {
            self.recompute_observer_flags();
            true
        } else {
            false
        }
    }

    /// Registers an observer directly during unit tests.
    #[cfg(test)]
    pub(crate) fn push_test_observer(&mut self, obs: CompiledObserver) {
        self.observers.push(Arc::new(obs));
        self.recompute_observer_flags();
    }
}

/// Queued lifecycle mutations applied at [`ModLifecycleFlush`].
#[derive(Resource, Default)]
pub(crate) struct PendingModLifecycleOps {
    unloads: Vec<ModId>,
}

/// Queues for permanent `OncePre` and `OncePost` anchors per schedule.
#[derive(Resource, Default)]
pub(crate) struct OnceQueues {
    queues: HashMap<(&'static str, OncePhase), VecDeque<OnceEntry>>,
}

impl OnceQueues {
    /// Canonicalizes `(schedule, phase)` for map lookup.
    fn key(schedule: &str, phase: OncePhase) -> (&'static str, OncePhase) {
        (intern_schedule_name(schedule), phase)
    }

    /// Appends a one-shot entry to the tail of its `(schedule, phase)` FIFO queue.
    pub(crate) fn push_entry(&mut self, entry: OnceEntry) {
        let key = Self::key(&entry.schedule_name, entry.phase);
        self.queues.entry(key).or_default().push_back(entry);
    }

    /// Purges all queued one-shot entries belonging to a disarmed or hot-swapped module.
    pub(crate) fn remove_for_mod(&mut self, mod_name: &str, faulted: &Arc<AtomicBool>) {
        for q in self.queues.values_mut() {
            q.retain(|e| !Arc::ptr_eq(&e.faulted, faulted) && e.mod_name != mod_name);
        }
    }

    /// Returns `true` when at least one entry is pending for `(schedule, phase)`.
    pub(crate) fn non_empty(&self, schedule: &'static str, phase: OncePhase) -> bool {
        self.queues
            .get(&(schedule, phase))
            .is_some_and(|q| !q.is_empty())
    }

    /// Drains all pending entries for `(schedule, phase)` in FIFO order.
    pub(crate) fn drain_for(&mut self, schedule: &'static str, phase: OncePhase) -> Vec<OnceEntry> {
        self.queues
            .get_mut(&(schedule, phase))
            .map(|q| q.drain(..).collect())
            .unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Custom Bevy `System` Wrapper for Dynamic Guest Entry Points
// ---------------------------------------------------------------------------

/// Custom Bevy [`System`] executing a Kratu / native `.cdylib` entry point and replaying `CmdBuf`s.
pub(crate) struct KalpaDynamicSystem {
    mod_id: ModId,
    mod_name: String,
    sys_name: String,
    entry_ptr: Arc<AtomicPtr<()>>,
    queries: Vec<CompiledQuery>,
    resources: Vec<CompiledResAccess>,
    when_state: Option<(HandleId, u32)>,
    enabled: Arc<AtomicBool>,
    faulted: Arc<AtomicBool>,
    last_run: Tick,
    pending_cmds: Vec<OwnedCmdSlab>,
    reusable_cmd_slab: OwnedCmdSlab,
    worker_scratch: WorkerScratch,
    dyn_states_comp_id: Option<ComponentId>,
    msg_queues_comp_id: Option<ComponentId>,
    last_duration_us: Arc<AtomicU64>,
    peak_duration_us: Arc<AtomicU64>,
}

impl System for KalpaDynamicSystem {
    type In = ();
    type Out = ();

    fn name(&self) -> DebugName {
        DebugName::owned(format!("kalpa::{}::{}", self.mod_name, self.sys_name))
    }

    fn flags(&self) -> SystemStateFlags {
        SystemStateFlags::DEFERRED
    }

    unsafe fn run_unsafe(&mut self, (): (), world: UnsafeWorldCell) -> Result<(), RunSystemError> {
        #[cfg(feature = "profiling")]
        {
            // SAFETY: `world` satisfies `System::run_unsafe` invariants for `KalpaDynamicSystem`.
            hotpath::measure_block!("KalpaDynamicSystem::run_unsafe", unsafe {
                self.run_unsafe_inner(world)
            })
        }
        #[cfg(not(feature = "profiling"))]
        {
            // SAFETY: `world` satisfies `System::run_unsafe` invariants for `KalpaDynamicSystem`.
            unsafe { self.run_unsafe_inner(world) }
        }
    }

    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn apply_deferred(&mut self, world: &mut World) {
        if !self.pending_cmds.is_empty() {
            super::cmd_replay::replay_cmd_slabs_slice(world, &self.pending_cmds, 0);
            for mut slab in self.pending_cmds.drain(..) {
                slab.clear_keep_cap();
                if slab.cap() > self.reusable_cmd_slab.cap() {
                    self.reusable_cmd_slab = slab;
                }
            }
        }
    }

    fn queue_deferred(&mut self, mut world: DeferredWorld) {
        if !self.pending_cmds.is_empty() {
            let slabs = core::mem::take(&mut self.pending_cmds);
            world.commands().queue(move |w: &mut World| {
                replay_cmd_slabs(w, slabs, 0);
            });
        }
    }

    fn initialize(&mut self, world: &mut World) -> SystemAccess {
        self.dyn_states_comp_id = world
            .components()
            .get_valid_id(core::any::TypeId::of::<DynamicStates>());
        self.msg_queues_comp_id = world
            .components()
            .get_valid_id(core::any::TypeId::of::<DynamicMessageQueues>());
        let reg_comp_id = world
            .components()
            .get_valid_id(core::any::TypeId::of::<KalpaHostRegistry>());
        let child_of_cid = world
            .components()
            .get_valid_id(core::any::TypeId::of::<ChildOf>());
        let relation_edges_cid = world
            .components()
            .get_valid_id(core::any::TypeId::of::<RelationEdges>());
        let has_child_of_rel_query = self.queries.iter().any(|q| {
            (q.kind & QUERY_KIND_RELATION_TARGET) != 0
                && child_of_cid.is_some()
                && q.terms.first().and_then(|t| t.comp_id) == child_of_cid
        });
        let children_cid = has_child_of_rel_query.then(|| world.register_component::<Children>());

        let mut access_set = FilteredAccessSet::new();
        for q in &self.queries {
            if (q.kind & QUERY_KIND_MESSAGE) != 0 {
                if let Some(cid) = self.msg_queues_comp_id {
                    access_set.add_resource_write(cid);
                }
                continue;
            }
            let is_rel_target = (q.kind & QUERY_KIND_RELATION_TARGET) != 0;
            if is_rel_target {
                let is_child_of = child_of_cid.is_some()
                    && q.terms.first().and_then(|t| t.comp_id) == child_of_cid;
                if is_child_of {
                    if let Some(cid) = children_cid {
                        let mut rel_fa = FilteredAccess::default();
                        rel_fa.add_read(cid);
                        access_set.add(rel_fa);
                    }
                } else if let Some(cid) = relation_edges_cid {
                    access_set.add_resource_read(cid);
                }
            }
            let mut fa = FilteredAccess::default();
            let term_slice = if is_rel_target {
                q.terms.get(1..).unwrap_or(&[])
            } else {
                q.terms.as_slice()
            };
            for t in term_slice {
                let Some(cid) = t.comp_id else {
                    continue;
                };
                if (t.flags & TERM_FILTER_WITHOUT) != 0 {
                    fa.and_without(cid);
                } else if (t.flags & TERM_FILTER_WITH) != 0 {
                    if (t.flags & (TERM_FILTER_CHANGED | TERM_FILTER_ADDED)) != 0 {
                        // Reading change ticks for `With<T> + Changed/Added` requires read access.
                        fa.add_read(cid);
                    } else {
                        fa.and_with(cid);
                    }
                } else if (t.flags & COL_FLAG_OPTIONAL) != 0 {
                    // Optional terms (`Option<&T>` / `Option<&mut T>`) MUST NOT call `and_with`,
                    // otherwise Bevy schedules this system concurrently with `Without<T>` systems
                    // even though we still visit entities lacking `T`.
                    if (t.flags & COL_FLAG_WRITE) != 0 {
                        fa.access_mut().add_write(cid);
                    } else {
                        fa.access_mut().add_read(cid);
                    }
                } else if (t.flags & COL_FLAG_WRITE) != 0 {
                    fa.add_write(cid);
                } else {
                    fa.add_read(cid);
                }
            }
            access_set.add(fa);
        }

        for r in &self.resources {
            if r.is_state {
                if let Some(cid) = self.dyn_states_comp_id {
                    access_set.add_resource_read(cid);
                }
            } else if let Some(cid) = r.comp_id {
                if r.writable {
                    access_set.add_resource_write(cid);
                } else {
                    access_set.add_resource_read(cid);
                }
            }
        }

        if self.when_state.is_some()
            && let Some(cid) = self.dyn_states_comp_id
        {
            access_set.add_resource_read(cid);
        }
        if let Some(cid) = reg_comp_id {
            access_set.add_resource_read(cid);
        }

        SystemAccess::Shared(access_set)
    }

    fn check_change_tick(&mut self, check: CheckChangeTicks) {
        self.last_run.check_tick(check);
    }

    fn get_last_run(&self) -> Tick {
        self.last_run
    }

    fn set_last_run(&mut self, last_run: Tick) {
        self.last_run = last_run;
    }
}

impl KalpaDynamicSystem {
    #[cfg(test)]
    pub(crate) fn new_for_test(mod_name: &str, sys: &StagedSystem) -> Self {
        Self {
            mod_id: ModId(0),
            mod_name: mod_name.to_owned(),
            sys_name: sys.name.clone(),
            entry_ptr: Arc::new(AtomicPtr::new(entry_fn_to_ptr(sys.entry_fn))),
            queries: sys.queries.clone(),
            resources: sys.resources.clone(),
            when_state: (sys.when_state_handle != HandleId::INVALID)
                .then_some((sys.when_state_handle, sys.when_state_variant)),
            enabled: Arc::new(AtomicBool::new(true)),
            faulted: Arc::new(AtomicBool::new(false)),
            last_run: Tick::new(0),
            pending_cmds: Vec::new(),
            reusable_cmd_slab: OwnedCmdSlab::empty(),
            worker_scratch: WorkerScratch::default(),
            dyn_states_comp_id: None,
            msg_queues_comp_id: None,
            last_duration_us: Arc::new(AtomicU64::new(0)),
            peak_duration_us: Arc::new(AtomicU64::new(0)),
        }
    }

    unsafe fn run_unsafe_inner(&mut self, world: UnsafeWorldCell) -> Result<(), RunSystemError> {
        if !self.enabled.load(Ordering::Relaxed) || self.faulted.load(Ordering::Relaxed) {
            return Ok(());
        }
        if let Some((state_h, variant)) = self.when_state {
            // SAFETY: `initialize` declared shared read access on `DynamicStates`.
            let in_state = unsafe { world.get_resource::<DynamicStates>() }
                .is_some_and(|s| s.is_in_state(state_h, variant));
            if !in_state {
                return Ok(());
            }
        }

        let ptr = self.entry_ptr.load(Ordering::Acquire);
        if ptr.is_null() {
            return Ok(());
        }
        // SAFETY: `entry_ptr` stores a `SystemEntryFn` from `entry_fn_to_ptr`; module eviction
        // removes/disarms this system at `ModLifecycleFlush` before freeing backing code pages.
        let entry_fn = unsafe { ptr_to_entry_fn(ptr) };

        // SAFETY: `initialize` declared shared read access on `KalpaHostRegistry`, which is never
        // mutated outside `ModLifecycleFlush`.
        let exported = unsafe { world.get_resource::<KalpaHostRegistry>() }
            .map_or(&[][..], KalpaHostRegistry::exported_slice);

        let this_run = world.change_tick();
        let shared = SharedSysData {
            world_cell: world,
            issuer_mod_id: Some(self.mod_id),
            mod_name: &self.mod_name,
            sys_name: &self.sys_name,
            last_run: self.last_run,
            this_run,
            queries: &self.queries,
            resources: &self.resources,
            exported_fns: exported,
            faulted: &self.faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let t0 = bevy::platform::time::Instant::now();
        shared.exec_with_reused_worker(
            &mut self.reusable_cmd_slab,
            &mut self.worker_scratch,
            &mut self.pending_cmds,
            |sys_ctx_ptr| {
                // SAFETY: `sys_ctx_ptr` points to a live stack `WorkerSysCtx` for this invocation.
                unsafe { entry_fn(sys_ctx_ptr) };
            },
        );
        let elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.last_duration_us.store(elapsed_us, Ordering::Relaxed);
        self.peak_duration_us
            .fetch_max(elapsed_us, Ordering::Relaxed);
        self.last_run = this_run;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Safe-Point Guard, Resource Init, and `ModLifecycleFlush`
// ---------------------------------------------------------------------------

/// Checks whether lifecycle/schedule mutation is safe right now (`leased <= {ModLifecycleFlush, Main}`).
pub(crate) fn is_lifecycle_safe_now(world: &World) -> bool {
    let Some(schedules) = world.get_resource::<Schedules>() else {
        return true;
    };
    let leased = schedules.get_temporarily_removed();
    let flush_label = ModLifecycleFlush.intern();
    let main_label = Main.intern();
    let only_flush_or_main = leased.iter().all(|l| *l == flush_label || *l == main_label);
    let flush_leased = leased.contains(&flush_label);
    let main_leased = leased.contains(&main_label);
    only_flush_or_main && (flush_leased || !main_leased)
}

/// Initializes host FFI resources, built-in handles, and permanent maintenance systems on `app`.
pub(crate) fn init_ffi_resources(app: &mut App) {
    app.init_resource::<crate::types::TrustMode>()
        .init_resource::<KalpaHostRegistry>()
        .init_resource::<KalpaRuntimeState>()
        .init_resource::<DynamicMessageQueues>()
        .init_resource::<OnceQueues>()
        .init_resource::<PendingModLifecycleOps>()
        .init_resource::<RelationEdges>()
        .init_resource::<PendingDebugGizmos>()
        .init_resource::<CachedReplayContext>()
        .init_resource::<KalpaRegistryRevision>();

    app.world_mut()
        .resource_scope(|world, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            reg.init_builtins(world);
        });

    app.add_systems(Startup, mark_startup_ran_system.after(KalpaDynamicSet))
        .add_systems(PostUpdate, flush_pending_gizmos_system)
        .add_systems(Last, swap_message_queues_system);
}

/// Records in `Startup` (after `KalpaDynamicSet`) that initial startup has already executed.
fn mark_startup_ran_system(mut rt: bevy::prelude::ResMut<KalpaRuntimeState>) {
    rt.startup_ran = true;
}

/// Rotates double-buffered `DynamicMessageQueues` (`buf_a <-> buf_b`) at the end of `Last`.
fn swap_message_queues_system(world: &mut World) {
    if let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>() {
        queues.swap_all();
    }
}

/// Executes queued module unloads, schedule reorders, and `ModHeap` / `Library` evictions at `ModLifecycleFlush`.
pub(crate) fn run_mod_lifecycle_flush(world: &mut World) {
    let unloads = world
        .get_resource_mut::<PendingModLifecycleOps>()
        .map(|mut p| core::mem::take(&mut p.unloads))
        .unwrap_or_default();

    for mod_id in unloads {
        evict_module_now(world, mod_id);
    }

    let reorder = world
        .get_resource_mut::<ScheduleControl>()
        .map(|mut sc| core::mem::replace(&mut sc.pending_reorder, false))
        .unwrap_or(false);
    if reorder {
        for name in DYNAMIC_SCHEDULES {
            with_schedule_mut(world, name, |w, sched| {
                let _ = sched.initialize(w);
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Module Loading, RAII Init Invocation, Hot-Swap, and Eviction
// ---------------------------------------------------------------------------

/// RAII guard that clears `HostCtxData::registry_during_init` back to null on scope exit so a raw
/// pointer to `KalpaHostRegistry` can never outlive `kalpa_module_init`.
struct InitRegistryGuard<'a>(&'a AtomicPtr<KalpaHostRegistry>);

impl Drop for InitRegistryGuard<'_> {
    fn drop(&mut self) {
        self.0.store(ptr::null_mut(), Ordering::Release);
    }
}

/// Shared initialization + rollback + commit driver parameterized by the backend's init invocation
/// (used by native `.cdylib`, Cranelift JIT, and browser `wasm32` loaders).
pub(crate) fn run_module_init_with_and_commit<F>(
    world: &mut World,
    heap_limit_bytes: usize,
    backend: ModuleBackend,
    call_init: F,
) -> Result<ModId, ModLoadError>
where
    F: FnOnce(*const KalpaHostApi, *mut LoadCtx, *const HostCtx, *mut ModCtx) -> KalpaResult,
{
    let faulted = Arc::new(AtomicBool::new(false));
    let mut mod_ctx = Box::new(ModCtxData {
        heap: ModHeap::new(heap_limit_bytes),
    });
    let reg_ptr = world
        .get_resource::<KalpaHostRegistry>()
        .map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut());
    let host_ctx = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted),
        registry_during_init: AtomicPtr::new(reg_ptr),
    });

    let (init_res, staged, last_err) = {
        let _reg_guard = InitRegistryGuard(&host_ctx.registry_during_init);
        let mut load_ctx = LoadCtxData {
            world,
            registry_during_init: &host_ctx.registry_during_init,
            staged: None,
            last_error: None,
        };
        let load_ctx_ptr = ptr::from_mut(&mut load_ctx).cast::<kalpa_abi::LoadCtx>();
        let host_ctx_ptr = ptr::from_ref(&*host_ctx).cast::<kalpa_abi::HostCtx>();
        let mod_ctx_ptr = ptr::from_mut(&mut *mod_ctx).cast::<kalpa_abi::ModCtx>();
        let res = call_init(&HOST_API, load_ctx_ptr, host_ctx_ptr, mod_ctx_ptr);
        (res, load_ctx.staged, load_ctx.last_error)
    };

    let Some(staged) = staged.filter(|_| init_res == KalpaResult::OK) else {
        // Compile-before-swap rollback: release new heap/contexts before freeing code pages.
        drop(mod_ctx);
        drop(host_ctx);
        backend.free();
        return Err(map_init_error(init_res, last_err));
    };

    commit_staged_module(world, staged, faulted, mod_ctx, host_ctx, backend)
}

/// Shared initialization + rollback + commit driver used by native `.cdylib` and Cranelift JIT loaders.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_module_init_and_commit(
    world: &mut World,
    init_fn: ModuleInitFn,
    heap_limit_bytes: usize,
    backend: ModuleBackend,
) -> Result<ModId, ModLoadError> {
    run_module_init_with_and_commit(world, heap_limit_bytes, backend, |api, lc, hc, mc| {
        // SAFETY: All 4 pointers satisfy the frozen `ModuleInitFn` contract and `backend` remains
        // live on the stack for the entire duration of `init_fn`.
        unsafe { init_fn(api, lc, hc, mc) }
    })
}

/// Loads a native `.cdylib` helper module from `path` with an isolated `ModHeap`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_native_dll_impl(
    world: &mut World,
    path: &Path,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    if !is_lifecycle_safe_now(world) {
        return Err(ModLoadError::ScheduleLeased);
    }

    let trust_mode = crate::trust::current_trust_mode(world);
    crate::trust::verify_native_library(&trust_mode, path)?;

    let shadow_path = shadow_copy_library(path)?;
    // SAFETY: `shadow_path` is a freshly copied dynamic library owned exclusively by this process.
    let lib = match unsafe { libloading::Library::new(&shadow_path) } {
        Ok(l) => l,
        Err(e) => {
            let _ = std::fs::remove_file(&shadow_path);
            return Err(ModLoadError::Library(e.to_string()));
        }
    };

    // SAFETY: Resolving `kalpa_module_init` with the frozen `ModuleInitFn` ABI signature.
    let init_fn: ModuleInitFn = match unsafe { lib.get::<ModuleInitFn>(KALPA_MODULE_INIT_SYMBOL) } {
        Ok(sym) => *sym,
        Err(e) => {
            drop(lib);
            let _ = std::fs::remove_file(&shadow_path);
            return Err(ModLoadError::Library(e.to_string()));
        }
    };

    run_module_init_and_commit(
        world,
        init_fn,
        heap_limit_bytes,
        ModuleBackend::Native { lib, shadow_path },
    )
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn load_native_dll_impl(
    _world: &mut World,
    path: &Path,
    _heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    Err(ModLoadError::Library(format!(
        "native DLL `{}` unsupported on wasm32; use load_wasm_dll",
        path.display()
    )))
}

/// Maps a Slot 0 failure (`KalpaResult` + optional detail) to a user-facing [`ModLoadError`].
fn map_init_error(res: KalpaResult, last_err: Option<(KalpaResult, String)>) -> ModLoadError {
    if let Some((code, name)) = last_err {
        if code == KalpaResult::ERR_SCHEMA_MISMATCH {
            return if name == "ABI" {
                ModLoadError::AbiMismatch
            } else {
                ModLoadError::SchemaMismatch(name)
            };
        }
        return ModLoadError::InitFailed(code);
    }
    if res == KalpaResult::ERR_SCHEMA_MISMATCH {
        return ModLoadError::SchemaMismatch(String::new());
    }
    ModLoadError::InitFailed(res)
}

/// Copies a `.cdylib` to a unique process/sequence temp path so the original file stays unlocked
/// for recompilation on Windows/macOS/Linux while loaded.
#[cfg(not(target_arch = "wasm32"))]
fn shadow_copy_library(src: &Path) -> Result<PathBuf, ModLoadError> {
    if !src.exists() {
        return Err(ModLoadError::Library(format!(
            "module not found: {}",
            src.display()
        )));
    }
    let seq = NEXT_SHADOW_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = src
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kalpa_mod.dylib");
    let dst = std::env::temp_dir().join(format!("kalpa_shadow_{pid}_{seq}_{file_name}"));
    std::fs::copy(src, &dst).map_err(|e| ModLoadError::Library(e.to_string()))?;
    Ok(dst)
}

/// Commits a validated [`StagedModule`], taking the zero-rebuild hot-swap path when topology matches.
pub(crate) fn commit_staged_module(
    world: &mut World,
    staged: StagedModule,
    faulted: Arc<AtomicBool>,
    mod_ctx: Box<ModCtxData>,
    host_ctx: Box<HostCtxData>,
    backend: ModuleBackend,
) -> Result<ModId, ModLoadError> {
    let new_topology: Vec<SystemTopologyKey> = staged
        .systems
        .iter()
        .filter(|s| is_scheduled_system(s))
        .map(SystemTopologyKey::from_staged)
        .collect();

    // Fast path: if an active module with the same name has identical system topology, swap
    // `SystemEntryFn` pointers in-place with zero Bevy `Schedule` rebuild.
    let existing_same_topo = world.get_resource::<KalpaRuntimeState>().and_then(|rt| {
        rt.modules
            .iter()
            .position(|m| m.name == staged.name && m.systems_topology == new_topology)
    });
    if let Some(idx) = existing_same_topo {
        return Ok(hot_swap_same_topology(
            world, idx, staged, faulted, mod_ctx, host_ctx, backend,
        ));
    }

    install_fresh_module(
        world,
        staged,
        new_topology,
        faulted,
        mod_ctx,
        host_ctx,
        backend,
    )
}

/// Fast path: atomically swaps `SystemEntryFn` pointers in-place with zero Bevy `Schedule` rebuild,
/// purges stale `OnceQueues`, replaces observers/state hooks/exports, and frees the old backend.
fn hot_swap_same_topology(
    world: &mut World,
    idx: usize,
    staged: StagedModule,
    faulted: Arc<AtomicBool>,
    mod_ctx: Box<ModCtxData>,
    mut host_ctx: Box<HostCtxData>,
    backend: ModuleBackend,
) -> ModId {
    let (existing_mod_id, existing_faulted) = {
        let m = &world.resource::<KalpaRuntimeState>().modules[idx];
        (m.id, m.faulted.clone())
    };
    existing_faulted.store(faulted.load(Ordering::Acquire), Ordering::Release);
    host_ctx.faulted = Arc::clone(&existing_faulted);

    // Purge any queued `OnceEntry` referencing the soon-to-be-freed `old_backend` before pushing new ones.
    if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
        queues.remove_for_mod(&staged.name, &existing_faulted);
    }

    let mut scheduled_entries = Vec::new();
    let mut once_systems = Vec::new();
    for s in &staged.systems {
        if let Some(phase) = once_phase_of(s.flags) {
            let entry = build_once_entry(
                Some(existing_mod_id),
                &staged.name,
                s,
                s.schedule_name.clone(),
                phase,
                &existing_faulted,
            );
            once_systems.push(entry.clone());
            enqueue_once_entry_impl(world, entry);
        } else if !is_state_transition(&s.schedule_name) {
            scheduled_entries.push(s.entry_fn);
        }
    }

    let (mod_id, stale_exports, old_mod_ctx, old_host_ctx, old_backend) = {
        let mut rt = world.resource_mut::<KalpaRuntimeState>();
        let m = &mut rt.modules[idx];
        let mod_id = m.id;
        for (slot, &entry_fn) in m.shared_entries.iter().zip(scheduled_entries.iter()) {
            slot.store(entry_fn_to_ptr(entry_fn), Ordering::Release);
        }
        m.once_systems = once_systems;
        let stale_exports: Vec<HandleId> = m
            .exported_handles
            .iter()
            .copied()
            .filter(|h| !staged.exported_handles.contains(h))
            .collect();
        m.exported_handles = staged.exported_handles;
        let old_mod_ctx = m.mod_ctx.replace(mod_ctx);
        let old_host_ctx = m.host_ctx.replace(host_ctx);
        let old_backend = m.backend.replace(backend);

        rt.observers.retain(|o| o.mod_id != mod_id);
        for (obs_idx, obs) in staged.observers.into_iter().enumerate() {
            rt.observers.push(compile_observer(
                mod_id,
                obs_idx as u32,
                &staged.name,
                obs,
                &existing_faulted,
            ));
        }
        rt.recompute_observer_flags();
        rt.state_systems.retain(|ss| ss.mod_id != mod_id);
        (
            mod_id,
            stale_exports,
            old_mod_ctx,
            old_host_ctx,
            old_backend,
        )
    };

    clear_stale_exports(world, &stale_exports);
    if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
        sc.entries
            .retain(|e| !(e.mod_id == mod_id && is_state_transition(&e.schedule_name)));
    }
    push_state_systems_into(world, mod_id, &staged.systems, &existing_faulted);

    // Mandatory eviction order for replaced module: ModHeap -> HostCtx -> Library / JITModule.
    drop(old_mod_ctx);
    drop(old_host_ctx);
    if let Some(b) = old_backend {
        b.free();
    }
    bump_registry_revision(world);
    mod_id
}

/// Fresh install or topology-changing reload: evicts any same-named predecessor (preserving
/// re-exported Slot 11 handles) and installs systems into their target Bevy schedules.
fn install_fresh_module(
    world: &mut World,
    staged: StagedModule,
    new_topology: Vec<SystemTopologyKey>,
    faulted: Arc<AtomicBool>,
    mod_ctx: Box<ModCtxData>,
    host_ctx: Box<HostCtxData>,
    backend: ModuleBackend,
) -> Result<ModId, ModLoadError> {
    // Topology changed or fresh load: evict any prior module with the same name first,
    // preserving exported function handles re-registered by `staged`.
    let prior_id = world.get_resource::<KalpaRuntimeState>().and_then(|rt| {
        rt.modules
            .iter()
            .find(|m| m.name == staged.name)
            .map(|m| m.id)
    });
    if let Some(old_id) = prior_id {
        evict_module_with_preserved_exports(world, old_id, &staged.exported_handles);
    }

    let startup_ran = world
        .get_resource::<KalpaRuntimeState>()
        .is_some_and(|rt| rt.startup_ran);
    let mod_id = ModId(NEXT_MOD_ID.fetch_add(1, Ordering::Relaxed));
    let mut shared_entries = Vec::new();
    let mut once_systems = Vec::new();
    let mut deferred_startup_runs = Vec::new();

    for sys in &staged.systems {
        if let Some(phase) = once_phase_of(sys.flags) {
            let entry = build_once_entry(
                Some(mod_id),
                &staged.name,
                sys,
                sys.schedule_name.clone(),
                phase,
                &faulted,
            );
            once_systems.push(entry.clone());
            enqueue_once_entry_impl(world, entry);
            continue;
        }
        if is_state_transition(&sys.schedule_name) {
            continue;
        }

        let entry_ptr = Arc::new(AtomicPtr::new(entry_fn_to_ptr(sys.entry_fn)));
        shared_entries.push(Arc::clone(&entry_ptr));

        if sys.schedule_name == "Startup" && startup_ran {
            // Only execute deferred `Startup` for a fresh module load (`prior_id.is_none()`),
            // never on topology-changing hot-swaps of an already-started module.
            if prior_id.is_none() {
                deferred_startup_runs.push(build_once_entry(
                    Some(mod_id),
                    &staged.name,
                    sys,
                    "PreUpdate".to_owned(),
                    OncePhase::Pre,
                    &faulted,
                ));
            }
            continue;
        }

        let enabled = Arc::new(AtomicBool::new(true));
        let last_duration_us = Arc::new(AtomicU64::new(0));
        let peak_duration_us = Arc::new(AtomicU64::new(0));
        if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
            sc.entries.push(SystemControlEntry {
                mod_id,
                name: sys.name.clone(),
                schedule_name: sys.schedule_name.clone(),
                enabled: Arc::clone(&enabled),
                last_duration_us: Arc::clone(&last_duration_us),
                peak_duration_us: Arc::clone(&peak_duration_us),
            });
        }

        let dyn_sys = KalpaDynamicSystem {
            mod_id,
            mod_name: staged.name.clone(),
            sys_name: sys.name.clone(),
            entry_ptr,
            queries: sys.queries.clone(),
            resources: sys.resources.clone(),
            when_state: (sys.when_state_handle != HandleId::INVALID)
                .then_some((sys.when_state_handle, sys.when_state_variant)),
            enabled,
            faulted: Arc::clone(&faulted),
            last_run: Tick::new(0),
            pending_cmds: Vec::new(),
            reusable_cmd_slab: OwnedCmdSlab::empty(),
            worker_scratch: WorkerScratch::default(),
            dyn_states_comp_id: None,
            msg_queues_comp_id: None,
            last_duration_us,
            peak_duration_us,
        };
        add_dynamic_system_to_schedule(world, mod_id, sys, dyn_sys);
    }

    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        for (obs_idx, obs) in staged.observers.into_iter().enumerate() {
            rt.observers.push(compile_observer(
                mod_id,
                obs_idx as u32,
                &staged.name,
                obs,
                &faulted,
            ));
        }
        rt.recompute_observer_flags();
        rt.modules.push(LoadedModule {
            id: mod_id,
            name: staged.name.clone(),
            systems_topology: new_topology,
            shared_entries,
            once_systems,
            exported_handles: staged.exported_handles,
            faulted: Arc::clone(&faulted),
            mod_ctx: Some(mod_ctx),
            host_ctx: Some(host_ctx),
            backend: Some(backend),
        });
    }
    push_state_systems_into(world, mod_id, &staged.systems, &faulted);

    #[cfg(feature = "kratu-jit")]
    if world
        .get_resource::<KalpaRuntimeState>()
        .is_some_and(|rt| rt.defer_startup)
    {
        if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
            rt.pending_batch_startups.extend(deferred_startup_runs);
        }
        return Ok(mod_id);
    }

    run_once_entries(world, deferred_startup_runs);
    bump_registry_revision(world);
    Ok(mod_id)
}

/// Increments [`KalpaRegistryRevision`] after module load, hot-swap, or eviction.
pub(crate) fn bump_registry_revision(world: &mut World) {
    if let Some(mut rev) = world.get_resource_mut::<KalpaRegistryRevision>() {
        rev.0 = rev.0.wrapping_add(1);
    }
}

/// Lists all registered `once` systems declared across currently loaded modules.
pub(crate) fn list_once_systems_impl(world: &World) -> Vec<OnceSystemInfo> {
    let Some(rt) = world.get_resource::<KalpaRuntimeState>() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in &rt.modules {
        for o in &m.once_systems {
            out.push(OnceSystemInfo {
                mod_id: m.id,
                mod_name: o.mod_name.clone(),
                name: o.sys_name.clone(),
                schedule_name: o.schedule_name.clone(),
                phase: o.phase,
            });
        }
    }
    out
}

/// Clears Slot 11 dispatch slots for exports removed across a reload and refreshes the snapshot.
fn clear_stale_exports(world: &mut World, stale_exports: &[HandleId]) {
    if !stale_exports.is_empty()
        && let Some(mut reg) = world.get_resource_mut::<KalpaHostRegistry>()
    {
        for &h in stale_exports {
            reg.clear_exported_fn(h);
        }
        reg.refresh_exported_snapshot();
    }
}

/// Begins deferring newly-loaded modules' `Startup` entries during an atomic DAG cascade.
#[cfg(feature = "kratu-jit")]
pub(crate) fn begin_startup_batch(world: &mut World) {
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.pending_batch_startups.clear();
        rt.defer_startup = true;
    }
}

/// Discards deferred `Startup` entries if a DAG cascade rolls back mid-batch.
#[cfg(feature = "kratu-jit")]
pub(crate) fn discard_startup_batch(world: &mut World) {
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.defer_startup = false;
        rt.pending_batch_startups.clear();
    }
}

/// Flushes all deferred `Startup` entries after every module in a DAG cascade commits cleanly.
#[cfg(feature = "kratu-jit")]
pub(crate) fn commit_startup_batch(world: &mut World) {
    let entries = if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.defer_startup = false;
        core::mem::take(&mut rt.pending_batch_startups)
    } else {
        return;
    };
    run_once_entries(world, entries);
}

/// Installs `OnEnter`/`OnExit` systems from `systems` into `KalpaRuntimeState` and `ScheduleControl`.
fn push_state_systems_into(
    world: &mut World,
    mod_id: ModId,
    systems: &[StagedSystem],
    faulted: &Arc<AtomicBool>,
) {
    let mut new_states = Vec::new();
    for sys in systems {
        if !is_state_transition(&sys.schedule_name) {
            continue;
        }
        let enabled = Arc::new(AtomicBool::new(true));
        if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
            sc.entries.push(SystemControlEntry {
                mod_id,
                name: sys.name.clone(),
                schedule_name: sys.schedule_name.clone(),
                enabled: Arc::clone(&enabled),
                last_duration_us: Arc::new(AtomicU64::new(0)),
                peak_duration_us: Arc::new(AtomicU64::new(0)),
            });
        }
        new_states.push(Arc::new(StateTransitionSystem {
            mod_id,
            name: sys.name.clone(),
            schedule_name: sys.schedule_name.clone(),
            state_handle: sys.schedule_state_handle,
            state_variant: sys.schedule_state_variant,
            entry_fn: sys.entry_fn,
            queries: sys.queries.clone(),
            resources: sys.resources.clone(),
            enabled,
            faulted: Arc::clone(faulted),
        }));
    }
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.state_systems.extend(new_states);
    }
}

/// Inserts `dyn_sys` into its target Bevy schedule with `KalpaDynamicSet`, `KalpaModSet`, and
/// `before`/`after` ordering against `ExternalSetRegistry` or `KalpaNamedSet`.
fn add_dynamic_system_to_schedule(
    world: &mut World,
    mod_id: ModId,
    sys: &StagedSystem,
    dyn_sys: KalpaDynamicSystem,
) {
    let lookup_ext = |set_name: &str| {
        world.get_resource::<ExternalSetRegistry>().and_then(|ext| {
            (!set_name.is_empty())
                .then(|| ext.get(&sys.schedule_name, set_name))
                .flatten()
        })
    };
    let ext_before = lookup_ext(&sys.before_set);
    let ext_after = lookup_ext(&sys.after_set);

    let sys_name = sys.name.clone();
    let set_name = sys.set_name.clone();
    let before_name = sys.before_set.clone();
    let after_name = sys.after_set.clone();

    with_schedule_mut(world, &sys.schedule_name, |_w, sched| {
        let mut cfg = dyn_sys
            .in_set(KalpaDynamicSet)
            .in_set(KalpaModSet(mod_id))
            .in_set(KalpaNamedSet(sys_name.clone()));
        if !set_name.is_empty() && set_name != sys_name {
            cfg = cfg.in_set(KalpaNamedSet(set_name));
        }
        if let Some(ext) = ext_before {
            cfg = cfg.before(ext);
        } else if !before_name.is_empty() {
            cfg = cfg.before(KalpaNamedSet(before_name));
        }
        if let Some(ext) = ext_after {
            cfg = cfg.after(ext);
        } else if !after_name.is_empty() {
            cfg = cfg.after(KalpaNamedSet(after_name));
        }
        sched.add_systems(cfg);
    });
}

/// Temporarily removes `schedule_name` from Bevy's `Schedules` resource to mutate it and reinserts it.
fn with_schedule_mut(
    world: &mut World,
    schedule_name: &str,
    f: impl FnOnce(&mut World, &mut Schedule),
) {
    let interned = intern_schedule_label(schedule_name);
    let removed = world
        .get_resource_mut::<Schedules>()
        .and_then(|mut schedules| schedules.remove_temporarily(interned));
    if let Some(mut sched) = removed {
        f(world, &mut sched);
        world.resource_mut::<Schedules>().reinsert(sched);
    } else if world.contains_resource::<Schedules>() {
        let mut sched = Schedule::new(interned);
        f(world, &mut sched);
        world.resource_mut::<Schedules>().insert(sched);
    }
}

/// Schedules `id` for unload at the next [`ModLifecycleFlush`], or evicts immediately if safe.
pub(crate) fn unload_mod_impl(world: &mut World, id: ModId) -> Result<(), ModLoadError> {
    let exists = world
        .get_resource::<KalpaRuntimeState>()
        .is_some_and(|rt| rt.modules.iter().any(|m| m.id == id));
    if !exists {
        return Err(ModLoadError::InitFailed(KalpaResult::ERR_NOT_FOUND));
    }

    if is_lifecycle_safe_now(world) {
        evict_module_now(world, id);
    } else if let Some(mut pending) = world.get_resource_mut::<PendingModLifecycleOps>() {
        pending.unloads.push(id);
    }
    Ok(())
}

/// Enforces mandatory eviction order: disarm systems/observers -> drop `ModHeap` -> free backend.
fn evict_module_now(world: &mut World, mod_id: ModId) {
    evict_module_with_preserved_exports(world, mod_id, &[]);
}

/// Evicts `mod_id` in strict 3-step order while preserving any Slot 11 handles in `preserved_exports`.
fn evict_module_with_preserved_exports(
    world: &mut World,
    mod_id: ModId,
    preserved_exports: &[HandleId],
) {
    let removed = world
        .get_resource_mut::<KalpaRuntimeState>()
        .and_then(|mut rt| {
            let pos = rt.modules.iter().position(|m| m.id == mod_id)?;
            let m = rt.modules.remove(pos);
            m.faulted.store(true, Ordering::Release);
            rt.observers.retain(|o| o.mod_id != mod_id);
            rt.recompute_observer_flags();
            rt.state_systems.retain(|s| s.mod_id != mod_id);
            #[cfg(feature = "kratu-jit")]
            rt.pending_batch_startups
                .retain(|e| !Arc::ptr_eq(&e.faulted, &m.faulted));
            Some(m)
        });

    let Some(mut module) = removed else {
        return;
    };

    // Step 1: Disarm `OnceQueues`, `ScheduleControl`, Slot 11 exports, and all 6 schedules.
    if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
        queues.remove_for_mod(&module.name, &module.faulted);
    }
    if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
        for entry in sc.entries.iter().filter(|e| e.mod_id == mod_id) {
            entry.enabled.store(false, Ordering::Release);
        }
        sc.entries.retain(|e| e.mod_id != mod_id);
    }
    let stale_exports: Vec<HandleId> = module
        .exported_handles
        .iter()
        .copied()
        .filter(|h| !preserved_exports.contains(h))
        .collect();
    clear_stale_exports(world, &stale_exports);

    for name in DYNAMIC_SCHEDULES {
        with_schedule_mut(world, name, |w, sched| {
            let _ = sched.remove_systems_in_set(
                KalpaModSet(mod_id),
                w,
                ScheduleCleanupPolicy::RemoveSystemsOnly,
            );
        });
    }

    // Step 2: Drop `ModHeap` in O(1) while surviving POD entities in Bevy remain untouched.
    drop(module.mod_ctx.take());
    drop(module.host_ctx.take());

    // Step 3: Drop `libloading::Library` or call `JITModule::free_memory()` safely.
    if let Some(backend) = module.backend.take() {
        backend.free();
    }
    bump_registry_revision(world);
}

// ---------------------------------------------------------------------------
// Permanent `OncePre`/`OncePost` Anchors & `OnEnter`/`OnExit` Dispatch
// ---------------------------------------------------------------------------

/// Appends a compiled [`OnceEntry`] onto [`OnceQueues`].
pub(crate) fn enqueue_once_entry_impl(world: &mut World, entry: OnceEntry) {
    if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
        queues.push_entry(entry);
    }
}

/// Implements `KalpaWorldExt::enqueue_once_fn` for a raw [`SystemEntryFn`].
pub(crate) fn enqueue_once_fn_impl(
    world: &mut World,
    schedule: &str,
    phase: OncePhase,
    entry: SystemEntryFn,
) {
    enqueue_once_entry_impl(
        world,
        OnceEntry {
            mod_id: None,
            mod_name: "once".to_owned(),
            sys_name: schedule.to_owned(),
            schedule_name: schedule.to_owned(),
            phase,
            entry_fn: entry,
            queries: Vec::new(),
            resources: Vec::new(),
            faulted: Arc::new(AtomicBool::new(false)),
        },
    );
}

/// Implements `KalpaWorldExt::trigger_once_systems`: re-enqueues all non-faulted modules' `once` entries.
pub(crate) fn trigger_once_systems_impl(world: &mut World) -> usize {
    let entries: Vec<OnceEntry> = world
        .get_resource::<KalpaRuntimeState>()
        .map(|rt| {
            rt.modules
                .iter()
                .filter(|m| !m.faulted.load(Ordering::Relaxed))
                .flat_map(|m| m.once_systems.iter().cloned())
                .collect()
        })
        .unwrap_or_default();
    let count = entries.len();
    for entry in entries {
        enqueue_once_entry_impl(world, entry);
    }
    count
}

/// Returns `true` if `(schedule_name, phase)` has queued one-shot entries.
pub(crate) fn once_queue_non_empty_impl(
    world: &World,
    schedule_name: &'static str,
    phase: OncePhase,
) -> bool {
    world
        .get_resource::<OnceQueues>()
        .is_some_and(|q| q.non_empty(schedule_name, phase))
}

/// Drains and runs all one-shot entries queued for `(schedule_name, phase)`.
pub(crate) fn run_once_queue_impl(
    world: &mut World,
    schedule_name: &'static str,
    phase: OncePhase,
) {
    let entries = world
        .get_resource_mut::<OnceQueues>()
        .map(|mut q| q.drain_for(schedule_name, phase))
        .unwrap_or_default();
    run_once_entries(world, entries);
}

/// Runs registered `OnExit` hooks for `exited`, followed by `OnEnter` hooks for `entered`.
pub(crate) fn dispatch_state_transition_systems_impl(
    world: &mut World,
    exited: &[(HandleId, u32)],
    entered: &[(HandleId, u32)],
) {
    let mut candidates = {
        let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() else {
            return;
        };
        if rt.state_systems.is_empty() {
            return;
        }
        let mut buf = core::mem::take(&mut rt.reusable_state_candidates);
        buf.clear();
        for s in &rt.state_systems {
            let target_list = if s.schedule_name == "OnExit" {
                exited
            } else {
                entered
            };
            if target_list.contains(&(s.state_handle, s.state_variant))
                && s.enabled.load(Ordering::Relaxed)
                && !s.faulted.load(Ordering::Relaxed)
            {
                buf.push(Arc::clone(s));
            }
        }
        if buf.is_empty() {
            rt.reusable_state_candidates = buf;
            return;
        }
        buf
    };

    for (sched_name, transitions) in [("OnExit", exited), ("OnEnter", entered)] {
        for &(state_h, var) in transitions {
            for sys in candidates.iter().filter(|s| {
                s.schedule_name == sched_name && s.state_handle == state_h && s.state_variant == var
            }) {
                run_one_shot_entry(
                    world,
                    Some(sys.mod_id),
                    "state",
                    &sys.name,
                    sys.entry_fn,
                    &sys.queries,
                    &sys.resources,
                    &sys.faulted,
                );
            }
        }
    }

    candidates.clear();
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.reusable_state_candidates = candidates;
    }
}

/// Executes a list of non-faulted [`OnceEntry`] hooks in order.
fn run_once_entries(world: &mut World, entries: Vec<OnceEntry>) {
    for entry in entries {
        if !entry.faulted.load(Ordering::Relaxed) {
            run_one_shot_entry(
                world,
                entry.mod_id,
                &entry.mod_name,
                &entry.sys_name,
                entry.entry_fn,
                &entry.queries,
                &entry.resources,
                &entry.faulted,
            );
        }
    }
}

/// Runs a single one-shot (`Once` / `OnEnter` / `OnExit`) function pointer against `&mut World`
/// and immediately replays any emitted `CmdBuf` slabs, reusing cached slab/scratch buffers.
#[allow(clippy::too_many_arguments)]
fn run_one_shot_entry(
    world: &mut World,
    issuer_mod_id: Option<ModId>,
    mod_name: &str,
    sys_name: &str,
    entry_fn: SystemEntryFn,
    queries: &[CompiledQuery],
    resources: &[CompiledResAccess],
    faulted: &AtomicBool,
) {
    let (mut reusable_slab, mut scratch, mut slabs) =
        world.get_resource_mut::<KalpaRuntimeState>().map_or_else(
            || (OwnedCmdSlab::empty(), WorkerScratch::default(), Vec::new()),
            |mut rt| {
                (
                    core::mem::take(&mut rt.reusable_one_shot_slab),
                    core::mem::take(&mut rt.reusable_one_shot_scratch),
                    core::mem::take(&mut rt.reusable_one_shot_slabs),
                )
            },
        );
    slabs.clear();

    let this_run = world.change_tick();
    let last_run = world.last_change_tick();
    {
        let world_cell = world.as_unsafe_world_cell();
        // SAFETY: `KalpaHostRegistry` is read-only throughout one-shot guest execution.
        let exported = unsafe { world_cell.get_resource::<KalpaHostRegistry>() }
            .map_or(&[][..], KalpaHostRegistry::exported_slice);
        let shared = SharedSysData {
            world_cell,
            issuer_mod_id,
            mod_name,
            sys_name,
            last_run,
            this_run,
            queries,
            resources,
            exported_fns: exported,
            faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        shared.exec_with_reused_worker(
            &mut reusable_slab,
            &mut scratch,
            &mut slabs,
            |sys_ctx_ptr| {
                // SAFETY: `sys_ctx_ptr` points to a live stack `WorkerSysCtx` for this one-shot execution.
                unsafe { entry_fn(sys_ctx_ptr) };
            },
        );
    }

    if !slabs.is_empty() {
        replay_cmd_slabs_slice(world, &slabs, 0);
        for mut slab in slabs.drain(..) {
            slab.clear_keep_cap();
            if slab.cap() > reusable_slab.cap() {
                reusable_slab = slab;
            }
        }
    }

    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        if reusable_slab.cap() >= rt.reusable_one_shot_slab.cap() {
            rt.reusable_one_shot_slab = reusable_slab;
        }
        rt.reusable_one_shot_scratch = scratch;
        rt.reusable_one_shot_slabs = slabs;
    }
}
