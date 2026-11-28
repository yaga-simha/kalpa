//! Module loading, shadow-copied `.cdylib` lifecycle, custom Bevy `System`, `ModLifecycleFlush`, and `OncePre`/`OncePost`.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::app::{App, FixedUpdate, Last, Main, PostUpdate, PreUpdate, Startup};
use bevy::ecs::change_detection::{CheckChangeTicks, Tick};
use bevy::ecs::component::ComponentId;
use bevy::ecs::query::{FilteredAccess, FilteredAccessSet};
use bevy::ecs::schedule::{
    IntoScheduleConfigs, ScheduleCleanupPolicy, ScheduleLabel, Schedules, SystemSet,
};
use bevy::ecs::system::{RunSystemError, System, SystemAccess, SystemStateFlags};
use bevy::ecs::world::DeferredWorld;
use bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy::prelude::{Entity, Resource, World};
use bevy::utils::prelude::DebugName;
use kalpa_abi::{
    COL_FLAG_WRITE, EntityBits, HandleId, KalpaResult, OBS_FLAG_ON_ADD, OBS_FLAG_ON_REMOVE,
    QUERY_KIND_MESSAGE, SYS_FLAG_ONCE_POST, SYS_FLAG_ONCE_PRE, SystemEntryFn, TERM_FILTER_WITH,
    TERM_FILTER_WITHOUT,
};
use parking_lot::Mutex;

use super::chunk_push::{
    CompiledQuery, CompiledResAccess, OwnedCmdSlab, SharedSysData, WorkerSysCtx,
};
use super::cmd_replay::{PendingDebugGizmos, flush_pending_gizmos_system, replay_cmd_slabs};
use super::host_api::{HOST_API, HostCtxData, LoadCtxData, ModCtxData, StagedModule, StagedSystem};
use super::mod_heap::ModHeap;
use super::registry::{DynamicMessageQueues, KalpaHostRegistry, RelationEdges};
use super::{KALPA_MODULE_INIT_SYMBOL, ModuleInitFn};
use crate::states::DynamicStates;
use crate::types::{
    ExternalSetRegistry, KalpaDynamicSet, ModId, ModLifecycleFlush, ModLoadError, OncePhase,
    ScheduleControl, SystemControlEntry,
};

static NEXT_MOD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SHADOW_SEQ: AtomicU64 = AtomicU64::new(1);

/// Internal `SystemSet` tagging all systems owned by a specific [`ModId`] for clean unload.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KalpaModSet(ModId);

/// Internal named `SystemSet` bridging `SystemDesc.set_name` / `before_set` / `after_set`.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
struct KalpaNamedSet(String);

/// Compiled observer record stored in [`KalpaRuntimeState`].
#[derive(Clone)]
pub(crate) struct CompiledObserver {
    pub(crate) mod_id: ModId,
    pub(crate) mod_name: String,
    pub(crate) name: String,
    pub(crate) event_handle: HandleId,
    pub(crate) target_entity: EntityBits,
    pub(crate) entry_fn: kalpa_abi::ObserverEntryFn,
    pub(crate) queries: Vec<CompiledQuery>,
    pub(crate) resources: Vec<CompiledResAccess>,
    pub(crate) flags: u32,
    pub(crate) active: bool,
    pub(crate) faulted: Arc<AtomicBool>,
}

/// Stored `OnEnter`/`OnExit` system record dispatched during `StateTransition`.
#[derive(Clone)]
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
    Native {
        lib: libloading::Library,
        shadow_path: PathBuf,
    },
    #[cfg(feature = "kratu-jit")]
    Jit(Box<Mutex<cranelift_jit::JITModule>>),
    #[cfg(test)]
    Dummy,
}

impl ModuleBackend {
    fn free(self) {
        match self {
            Self::Native { lib, shadow_path } => {
                drop(lib);
                let _ = std::fs::remove_file(shadow_path);
            }
            #[cfg(feature = "kratu-jit")]
            Self::Jit(jit) => {
                // SAFETY: Caller has disarmed all dynamic systems, observers, state systems, and `OnceQueues`
                // referencing executable pages or data owned by `jit`, and dropped `ModHeap` first.
                unsafe { jit.into_inner().free_memory() };
            }
            #[cfg(test)]
            Self::Dummy => {}
        }
    }
}

/// Stored one-shot system record with full query, resource, and fault state.
#[derive(Clone)]
pub(crate) struct OnceEntry {
    pub(crate) mod_name: String,
    pub(crate) sys_name: String,
    pub(crate) schedule_name: String,
    pub(crate) phase: OncePhase,
    pub(crate) entry_fn: SystemEntryFn,
    pub(crate) queries: Vec<CompiledQuery>,
    pub(crate) resources: Vec<CompiledResAccess>,
    pub(crate) faulted: Arc<AtomicBool>,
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

/// Host resource holding active modules, dynamic observers, state-transition systems, and pending ops.
#[derive(Resource, Default)]
pub(crate) struct KalpaRuntimeState {
    modules: Vec<LoadedModule>,
    observers: Vec<CompiledObserver>,
    state_systems: Vec<StateTransitionSystem>,
    startup_ran: bool,
    #[cfg(feature = "kratu-jit")]
    defer_startup: bool,
    #[cfg(feature = "kratu-jit")]
    pending_batch_startups: Vec<OnceEntry>,
}

impl KalpaRuntimeState {
    pub(crate) fn matching_observers(
        &self,
        event_handle: HandleId,
        required_flag: u32,
        target_bits: EntityBits,
    ) -> Vec<CompiledObserver> {
        self.observers
            .iter()
            .filter(|o| {
                o.active
                    && !o.faulted.load(Ordering::Relaxed)
                    && o.event_handle == event_handle
                    && ((required_flag == 0
                        && (o.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) == 0)
                        || (required_flag != 0 && (o.flags & required_flag) != 0))
                    && (o.target_entity == EntityBits::INVALID || o.target_entity == target_bits)
            })
            .cloned()
            .collect()
    }

    pub(crate) fn attach_observer_index(&mut self, observer_idx: u32, target: EntityBits) {
        if let Some(obs) = self.observers.get_mut(observer_idx as usize) {
            obs.target_entity = target;
            obs.active = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn push_test_observer(&mut self, obs: CompiledObserver) {
        self.observers.push(obs);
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
    fn key(schedule: &str, phase: OncePhase) -> (&'static str, OncePhase) {
        let interned = match schedule {
            "Startup" => "Startup",
            "PreUpdate" => "PreUpdate",
            "Update" => "Update",
            "FixedUpdate" => "FixedUpdate",
            "PostUpdate" => "PostUpdate",
            "Last" => "Last",
            _ => "Update",
        };
        (interned, phase)
    }

    pub(crate) fn push_entry(&mut self, entry: OnceEntry) {
        let key = Self::key(&entry.schedule_name, entry.phase);
        self.queues.entry(key).or_default().push_back(entry);
    }

    pub(crate) fn remove_for_mod(&mut self, mod_name: &str, faulted: &Arc<AtomicBool>) {
        for q in self.queues.values_mut() {
            q.retain(|e| !Arc::ptr_eq(&e.faulted, faulted) && e.mod_name != mod_name);
        }
    }

    pub(crate) fn non_empty(&self, schedule: &'static str, phase: OncePhase) -> bool {
        self.queues
            .get(&(schedule, phase))
            .is_some_and(|q| !q.is_empty())
    }

    pub(crate) fn drain_for(&mut self, schedule: &'static str, phase: OncePhase) -> Vec<OnceEntry> {
        self.queues
            .get_mut(&(schedule, phase))
            .map(|q| q.drain(..).collect())
            .unwrap_or_default()
    }
}

/// Custom Bevy `System` executing a Kratu / native `.cdylib` entry point and replaying `CmdBuf`s.
struct KalpaDynamicSystem {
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
    dyn_states_comp_id: Option<ComponentId>,
    msg_queues_comp_id: Option<ComponentId>,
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
        if !self.enabled.load(Ordering::Relaxed) || self.faulted.load(Ordering::Relaxed) {
            return Ok(());
        }
        if let Some((state_h, variant)) = self.when_state {
            // SAFETY: `initialize` declared read access on `DynamicStates`.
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
        // SAFETY: `entry_ptr` stores a valid `SystemEntryFn` pointer transmuted from function pointer.
        let entry_fn: SystemEntryFn = unsafe { core::mem::transmute(ptr) };

        // SAFETY: `KalpaHostRegistry` is read-only outside `ModLifecycleFlush`.
        let exported = unsafe { world.get_resource::<KalpaHostRegistry>() }
            .map(KalpaHostRegistry::exported_snapshot)
            .unwrap_or_default();

        let this_run = world.change_tick();
        let mut collected = Vec::new();
        {
            let shared = SharedSysData {
                world_cell: world,
                mod_name: &self.mod_name,
                sys_name: &self.sys_name,
                last_run: self.last_run,
                this_run,
                queries: &self.queries,
                resources: &self.resources,
                exported_fns: &exported,
                faulted: &self.faulted,
                worker_cmds: Mutex::new(Vec::new()),
            };
            let mut worker = WorkerSysCtx::new(&shared);
            let sys_ctx_ptr =
                (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<kalpa_abi::SysCtx>();
            // SAFETY: `sys_ctx_ptr` points to valid `WorkerSysCtx` for the duration of `entry_fn`.
            unsafe { entry_fn(sys_ctx_ptr) };
            worker.finish_into(&mut collected);
            collected.extend(shared.worker_cmds.into_inner());
        }
        self.pending_cmds.extend(collected);
        self.last_run = this_run;
        Ok(())
    }

    fn apply_deferred(&mut self, world: &mut World) {
        if self.pending_cmds.is_empty() {
            return;
        }
        let slabs = core::mem::take(&mut self.pending_cmds);
        replay_cmd_slabs(world, slabs, 0);
    }

    fn queue_deferred(&mut self, mut world: DeferredWorld) {
        if self.pending_cmds.is_empty() {
            return;
        }
        let slabs = core::mem::take(&mut self.pending_cmds);
        world.commands().queue(move |w: &mut World| {
            replay_cmd_slabs(w, slabs, 0);
        });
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

        let mut access_set = FilteredAccessSet::new();
        for q in &self.queries {
            if (q.kind & QUERY_KIND_MESSAGE) != 0 {
                if let Some(cid) = self.msg_queues_comp_id {
                    access_set.add_resource_write(cid);
                }
                continue;
            }
            let mut fa = FilteredAccess::default();
            for t in &q.terms {
                let Some(cid) = t.comp_id else {
                    continue;
                };
                if (t.flags & TERM_FILTER_WITH) != 0 {
                    fa.and_with(cid);
                } else if (t.flags & TERM_FILTER_WITHOUT) != 0 {
                    fa.and_without(cid);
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

/// Initializes host FFI resources and built-in handles on `app`.
pub(crate) fn init_ffi_resources(app: &mut App) {
    app.init_resource::<KalpaHostRegistry>()
        .init_resource::<KalpaRuntimeState>()
        .init_resource::<DynamicMessageQueues>()
        .init_resource::<OnceQueues>()
        .init_resource::<PendingModLifecycleOps>()
        .init_resource::<RelationEdges>()
        .init_resource::<PendingDebugGizmos>();

    app.world_mut()
        .resource_scope(|world, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            reg.init_builtins(world);
        });

    app.add_systems(Startup, mark_startup_ran_system.after(KalpaDynamicSet))
        .add_systems(PostUpdate, flush_pending_gizmos_system)
        .add_systems(Last, swap_message_queues_system);
}

fn mark_startup_ran_system(mut rt: bevy::prelude::ResMut<KalpaRuntimeState>) {
    rt.startup_ran = true;
}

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
        rebuild_dynamic_schedules(world);
    }
}

fn rebuild_dynamic_schedules(world: &mut World) {
    let labels = [
        "Startup",
        "PreUpdate",
        "Update",
        "FixedUpdate",
        "PostUpdate",
        "Last",
    ];
    for name in labels {
        with_schedule_mut(world, name, |w, sched| {
            let _ = sched.initialize(w);
        });
    }
}

/// Loads a native `.cdylib` helper module from `path` with an isolated `ModHeap`.
pub(crate) fn load_native_dll_impl(
    world: &mut World,
    path: &Path,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    if !is_lifecycle_safe_now(world) {
        return Err(ModLoadError::ScheduleLeased);
    }

    let shadow_path = shadow_copy_library(path)?;
    // SAFETY: `shadow_path` is a freshly copied dynamic library owned exclusively by this host process.
    let lib = match unsafe { libloading::Library::new(&shadow_path) } {
        Ok(l) => l,
        Err(e) => {
            let _ = std::fs::remove_file(&shadow_path);
            return Err(ModLoadError::Library(e.to_string()));
        }
    };

    // SAFETY: Resolving `kalpa_module_init` with the frozen `ModuleInitFn` signature.
    let init_fn: ModuleInitFn = match unsafe { lib.get::<ModuleInitFn>(KALPA_MODULE_INIT_SYMBOL) } {
        Ok(sym) => *sym,
        Err(e) => {
            drop(lib);
            let _ = std::fs::remove_file(&shadow_path);
            return Err(ModLoadError::Library(e.to_string()));
        }
    };

    let faulted = Arc::new(AtomicBool::new(false));
    let mut mod_ctx = Box::new(ModCtxData {
        heap: ModHeap::new(heap_limit_bytes),
    });

    let reg_ptr = world
        .get_resource::<KalpaHostRegistry>()
        .map_or(core::ptr::null_mut(), |r| {
            (r as *const KalpaHostRegistry) as *mut KalpaHostRegistry
        });

    let host_ctx = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted),
        registry_during_init: AtomicPtr::new(reg_ptr),
    });

    let (init_res, staged, last_err) = {
        let mut load_ctx = LoadCtxData {
            world,
            staged: None,
            last_error: None,
        };
        let load_ctx_ptr = (&mut load_ctx as *mut LoadCtxData<'_>).cast::<kalpa_abi::LoadCtx>();
        let host_ctx_ptr = (&*host_ctx as *const HostCtxData).cast::<kalpa_abi::HostCtx>();
        let mod_ctx_ptr = (&mut *mod_ctx as *mut ModCtxData).cast::<kalpa_abi::ModCtx>();
        // SAFETY: All 4 pointers match the frozen `ModuleInitFn` contract for the duration of this call.
        let res = unsafe { init_fn(&HOST_API, load_ctx_ptr, host_ctx_ptr, mod_ctx_ptr) };
        (res, load_ctx.staged, load_ctx.last_error)
    };
    host_ctx
        .registry_during_init
        .store(core::ptr::null_mut(), Ordering::Release);

    if init_res != KalpaResult::OK || staged.is_none() {
        // Compile-before-swap rollback: tear down newly opened library/heap cleanly, leaving existing modules intact.
        drop(mod_ctx);
        drop(lib);
        let _ = std::fs::remove_file(&shadow_path);
        return Err(map_init_error(init_res, last_err));
    }

    let Some(staged) = staged else {
        drop(mod_ctx);
        drop(lib);
        let _ = std::fs::remove_file(&shadow_path);
        return Err(ModLoadError::InitFailed(KalpaResult::ERR_INVALID_ARG));
    };

    commit_staged_module(
        world,
        staged,
        faulted,
        mod_ctx,
        host_ctx,
        ModuleBackend::Native { lib, shadow_path },
    )
}

pub(crate) fn map_init_error(
    res: KalpaResult,
    last_err: Option<(KalpaResult, String)>,
) -> ModLoadError {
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

pub(crate) fn commit_staged_module(
    world: &mut World,
    staged: StagedModule,
    faulted: Arc<AtomicBool>,
    mod_ctx: Box<ModCtxData>,
    mut host_ctx: Box<HostCtxData>,
    backend: ModuleBackend,
) -> Result<ModId, ModLoadError> {
    let new_topology: Vec<SystemTopologyKey> = staged
        .systems
        .iter()
        .filter(|s| {
            (s.flags & (SYS_FLAG_ONCE_PRE | SYS_FLAG_ONCE_POST)) == 0
                && s.schedule_name != "OnEnter"
                && s.schedule_name != "OnExit"
        })
        .map(SystemTopologyKey::from_staged)
        .collect();

    // Check if an existing module with the same name can do an in-place `SystemEntryFn` hot-swap.
    let existing_same_topo = world.get_resource::<KalpaRuntimeState>().and_then(|rt| {
        rt.modules
            .iter()
            .position(|m| m.name == staged.name && m.systems_topology == new_topology)
    });

    if let Some(idx) = existing_same_topo {
        let existing_faulted = world.resource::<KalpaRuntimeState>().modules[idx]
            .faulted
            .clone();
        let init_faulted = faulted.load(Ordering::Acquire);
        existing_faulted.store(init_faulted, Ordering::Release);
        host_ctx.faulted = Arc::clone(&existing_faulted);

        // Purge any queued `OnceEntry` items referencing the soon-to-be-freed `old_backend`
        // before enqueuing replacements.
        if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
            queues.remove_for_mod(&staged.name, &existing_faulted);
        }

        let mut scheduled_entries = Vec::new();
        let mut once_systems = Vec::new();
        for s in &staged.systems {
            if (s.flags & (SYS_FLAG_ONCE_PRE | SYS_FLAG_ONCE_POST)) != 0 {
                let phase = if (s.flags & SYS_FLAG_ONCE_PRE) != 0 {
                    OncePhase::Pre
                } else {
                    OncePhase::Post
                };
                let entry = OnceEntry {
                    mod_name: staged.name.clone(),
                    sys_name: s.name.clone(),
                    schedule_name: s.schedule_name.clone(),
                    phase,
                    entry_fn: s.entry_fn,
                    queries: s.queries.clone(),
                    resources: s.resources.clone(),
                    faulted: Arc::clone(&existing_faulted),
                };
                once_systems.push(entry.clone());
                enqueue_once_entry_impl(world, entry);
            } else if s.schedule_name != "OnEnter" && s.schedule_name != "OnExit" {
                scheduled_entries.push(s.entry_fn);
            }
        }

        let (mod_id, stale_exports, old_mod_ctx, old_host_ctx, old_backend) = {
            let mut rt = world.resource_mut::<KalpaRuntimeState>();
            let m = &mut rt.modules[idx];
            let mod_id = m.id;
            for (slot, entry_fn) in m.shared_entries.iter().zip(scheduled_entries.iter()) {
                slot.store((*entry_fn as *const ()) as *mut (), Ordering::Release);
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
            for obs in staged.observers {
                rt.observers.push(CompiledObserver {
                    mod_id,
                    mod_name: staged.name.clone(),
                    name: obs.name,
                    event_handle: obs.event_handle,
                    target_entity: obs.target_entity,
                    entry_fn: obs.entry_fn,
                    queries: obs.queries,
                    resources: obs.resources,
                    flags: obs.flags,
                    active: obs.target_entity == EntityBits::INVALID
                        || (obs.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) != 0,
                    faulted: Arc::clone(&existing_faulted),
                });
            }
            rt.state_systems.retain(|ss| ss.mod_id != mod_id);
            (
                mod_id,
                stale_exports,
                old_mod_ctx,
                old_host_ctx,
                old_backend,
            )
        };
        if !stale_exports.is_empty()
            && let Some(mut reg) = world.get_resource_mut::<KalpaHostRegistry>()
        {
            for h in stale_exports {
                reg.clear_exported_fn(h);
            }
            reg.refresh_exported_snapshot();
        }
        push_state_systems_into(
            world,
            mod_id,
            &staged.name,
            &staged.systems,
            &existing_faulted,
        );

        // Mandatory eviction order for replaced module: ModHeap -> HostCtx -> Library / JITModule.
        drop(old_mod_ctx);
        drop(old_host_ctx);
        if let Some(b) = old_backend {
            b.free();
        }
        return Ok(mod_id);
    }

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
        if (sys.flags & (SYS_FLAG_ONCE_PRE | SYS_FLAG_ONCE_POST)) != 0 {
            let phase = if (sys.flags & SYS_FLAG_ONCE_PRE) != 0 {
                OncePhase::Pre
            } else {
                OncePhase::Post
            };
            let entry = OnceEntry {
                mod_name: staged.name.clone(),
                sys_name: sys.name.clone(),
                schedule_name: sys.schedule_name.clone(),
                phase,
                entry_fn: sys.entry_fn,
                queries: sys.queries.clone(),
                resources: sys.resources.clone(),
                faulted: Arc::clone(&faulted),
            };
            once_systems.push(entry.clone());
            enqueue_once_entry_impl(world, entry);
            continue;
        }
        if sys.schedule_name == "OnEnter" || sys.schedule_name == "OnExit" {
            continue;
        }

        let entry_ptr = Arc::new(AtomicPtr::new((sys.entry_fn as *const ()) as *mut ()));
        shared_entries.push(Arc::clone(&entry_ptr));

        if sys.schedule_name == "Startup" && startup_ran {
            // Only execute deferred `Startup` for a fresh module load (`prior_id.is_none()`),
            // never on topology-changing hot-swaps of an already-started module.
            if prior_id.is_none() {
                deferred_startup_runs.push(OnceEntry {
                    mod_name: staged.name.clone(),
                    sys_name: sys.name.clone(),
                    schedule_name: "PreUpdate".to_owned(),
                    phase: OncePhase::Pre,
                    entry_fn: sys.entry_fn,
                    queries: sys.queries.clone(),
                    resources: sys.resources.clone(),
                    faulted: Arc::clone(&faulted),
                });
            }
            continue;
        }

        let enabled = Arc::new(AtomicBool::new(true));
        if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
            sc.entries.push(SystemControlEntry {
                mod_id,
                name: sys.name.clone(),
                schedule_name: sys.schedule_name.clone(),
                enabled: Arc::clone(&enabled),
            });
        }

        let dyn_sys = KalpaDynamicSystem {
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
            dyn_states_comp_id: None,
            msg_queues_comp_id: None,
        };

        add_dynamic_system_to_schedule(world, mod_id, sys, dyn_sys);
    }

    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        for obs in staged.observers {
            rt.observers.push(CompiledObserver {
                mod_id,
                mod_name: staged.name.clone(),
                name: obs.name,
                event_handle: obs.event_handle,
                target_entity: obs.target_entity,
                entry_fn: obs.entry_fn,
                queries: obs.queries,
                resources: obs.resources,
                flags: obs.flags,
                active: obs.target_entity == EntityBits::INVALID
                    || (obs.flags & (OBS_FLAG_ON_ADD | OBS_FLAG_ON_REMOVE)) != 0,
                faulted: Arc::clone(&faulted),
            });
        }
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
    push_state_systems_into(world, mod_id, &staged.name, &staged.systems, &faulted);

    #[cfg(feature = "kratu-jit")]
    {
        let defer = world
            .get_resource::<KalpaRuntimeState>()
            .is_some_and(|rt| rt.defer_startup);
        if defer {
            if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
                rt.pending_batch_startups.extend(deferred_startup_runs);
            }
            return Ok(mod_id);
        }
    }

    for entry in deferred_startup_runs {
        if !entry.faulted.load(Ordering::Relaxed) {
            run_one_shot_entry(
                world,
                &entry.mod_name,
                &entry.sys_name,
                entry.entry_fn,
                &entry.queries,
                &entry.resources,
                &entry.faulted,
            );
        }
    }

    Ok(mod_id)
}

#[cfg(feature = "kratu-jit")]
pub(crate) fn begin_startup_batch(world: &mut World) {
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.pending_batch_startups.clear();
        rt.defer_startup = true;
    }
}

#[cfg(feature = "kratu-jit")]
pub(crate) fn discard_startup_batch(world: &mut World) {
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.defer_startup = false;
        rt.pending_batch_startups.clear();
    }
}

#[cfg(feature = "kratu-jit")]
pub(crate) fn commit_startup_batch(world: &mut World) {
    let entries = if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.defer_startup = false;
        core::mem::take(&mut rt.pending_batch_startups)
    } else {
        return;
    };

    for entry in entries {
        if !entry.faulted.load(Ordering::Relaxed) {
            run_one_shot_entry(
                world,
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

fn push_state_systems_into(
    world: &mut World,
    mod_id: ModId,
    mod_name: &str,
    systems: &[StagedSystem],
    faulted: &Arc<AtomicBool>,
) {
    let mut new_states = Vec::new();
    for sys in systems {
        if sys.schedule_name != "OnEnter" && sys.schedule_name != "OnExit" {
            continue;
        }
        let enabled = Arc::new(AtomicBool::new(true));
        if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
            sc.entries.push(SystemControlEntry {
                mod_id,
                name: sys.name.clone(),
                schedule_name: sys.schedule_name.clone(),
                enabled: Arc::clone(&enabled),
            });
        }
        new_states.push(StateTransitionSystem {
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
        });
    }
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.state_systems.extend(new_states);
    }
    let _ = mod_name;
}

fn add_dynamic_system_to_schedule(
    world: &mut World,
    mod_id: ModId,
    sys: &StagedSystem,
    dyn_sys: KalpaDynamicSystem,
) {
    let ext_before = world.get_resource::<ExternalSetRegistry>().and_then(|ext| {
        (!sys.before_set.is_empty())
            .then(|| ext.get(&sys.schedule_name, &sys.before_set))
            .flatten()
    });
    let ext_after = world.get_resource::<ExternalSetRegistry>().and_then(|ext| {
        (!sys.after_set.is_empty())
            .then(|| ext.get(&sys.schedule_name, &sys.after_set))
            .flatten()
    });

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

fn with_schedule_mut(
    world: &mut World,
    schedule_name: &str,
    f: impl FnOnce(&mut World, &mut bevy::prelude::Schedule),
) {
    let interned = match schedule_name {
        "Startup" => Startup.intern(),
        "PreUpdate" => PreUpdate.intern(),
        "FixedUpdate" => FixedUpdate.intern(),
        "PostUpdate" => PostUpdate.intern(),
        "Last" => Last.intern(),
        _ => bevy::app::Update.intern(),
    };
    let removed = {
        let Some(mut schedules) = world.get_resource_mut::<Schedules>() else {
            return;
        };
        schedules.remove_temporarily(interned)
    };
    if let Some(mut sched) = removed {
        f(world, &mut sched);
        world.resource_mut::<Schedules>().reinsert(sched);
    } else {
        let mut sched = bevy::prelude::Schedule::new(interned);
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

/// Enforces mandatory eviction order: disarm systems/observers -> drop `ModHeap` -> drop `Library`.
fn evict_module_now(world: &mut World, mod_id: ModId) {
    evict_module_with_preserved_exports(world, mod_id, &[]);
}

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
            rt.state_systems.retain(|s| s.mod_id != mod_id);
            #[cfg(feature = "kratu-jit")]
            rt.pending_batch_startups
                .retain(|e| !Arc::ptr_eq(&e.faulted, &m.faulted));
            Some(m)
        });

    let Some(mut module) = removed else {
        return;
    };

    // 1. Disarm systems, observers, and queued `once` entries, and remove from schedules.
    if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
        queues.remove_for_mod(&module.name, &module.faulted);
    }
    if let Some(mut sc) = world.get_resource_mut::<ScheduleControl>() {
        for entry in sc.entries.iter().filter(|e| e.mod_id == mod_id) {
            entry.enabled.store(false, Ordering::Release);
        }
        sc.entries.retain(|e| e.mod_id != mod_id);
    }
    if let Some(mut reg) = world.get_resource_mut::<KalpaHostRegistry>() {
        let mut cleared_any = false;
        for &h in &module.exported_handles {
            if !preserved_exports.contains(&h) {
                reg.clear_exported_fn(h);
                cleared_any = true;
            }
        }
        if cleared_any {
            reg.refresh_exported_snapshot();
        }
    }

    let labels = [
        "Startup",
        "PreUpdate",
        "Update",
        "FixedUpdate",
        "PostUpdate",
        "Last",
    ];
    for name in labels {
        with_schedule_mut(world, name, |w, sched| {
            let _ = sched.remove_systems_in_set(
                KalpaModSet(mod_id),
                w,
                ScheduleCleanupPolicy::RemoveSystemsOnly,
            );
        });
    }

    // 2. Drop `ModHeap` in O(1) while surviving POD entities in Bevy remain untouched.
    drop(module.mod_ctx.take());
    drop(module.host_ctx.take());

    // 3. Drop `libloading::Library` or call `JITModule::free_memory()` safely.
    if let Some(backend) = module.backend.take() {
        backend.free();
    }
}

pub(crate) fn enqueue_once_entry_impl(world: &mut World, entry: OnceEntry) {
    if let Some(mut queues) = world.get_resource_mut::<OnceQueues>() {
        queues.push_entry(entry);
    }
}

pub(crate) fn enqueue_once_fn_impl(
    world: &mut World,
    schedule: &str,
    phase: OncePhase,
    entry: SystemEntryFn,
) {
    enqueue_once_entry_impl(
        world,
        OnceEntry {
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

pub(crate) fn once_queue_non_empty_impl(
    world: &World,
    schedule_name: &'static str,
    phase: OncePhase,
) -> bool {
    world
        .get_resource::<OnceQueues>()
        .is_some_and(|q| q.non_empty(schedule_name, phase))
}

pub(crate) fn run_once_queue_impl(
    world: &mut World,
    schedule_name: &'static str,
    phase: OncePhase,
) {
    let entries = world
        .get_resource_mut::<OnceQueues>()
        .map(|mut q| q.drain_for(schedule_name, phase))
        .unwrap_or_default();

    for entry in entries {
        if entry.faulted.load(Ordering::Relaxed) {
            continue;
        }
        run_one_shot_entry(
            world,
            &entry.mod_name,
            &entry.sys_name,
            entry.entry_fn,
            &entry.queries,
            &entry.resources,
            &entry.faulted,
        );
    }
}

pub(crate) fn dispatch_state_transition_systems_impl(
    world: &mut World,
    exited: &[(HandleId, u32)],
    entered: &[(HandleId, u32)],
) {
    let candidates: Vec<StateTransitionSystem> = world
        .get_resource::<KalpaRuntimeState>()
        .map(|rt| rt.state_systems.clone())
        .unwrap_or_default();

    for &(state_h, var) in exited {
        for sys in candidates.iter().filter(|s| {
            s.schedule_name == "OnExit"
                && s.state_handle == state_h
                && s.state_variant == var
                && s.enabled.load(Ordering::Relaxed)
                && !s.faulted.load(Ordering::Relaxed)
        }) {
            run_one_shot_entry(
                world,
                "state",
                &sys.name,
                sys.entry_fn,
                &sys.queries,
                &sys.resources,
                &sys.faulted,
            );
        }
    }

    for &(state_h, var) in entered {
        for sys in candidates.iter().filter(|s| {
            s.schedule_name == "OnEnter"
                && s.state_handle == state_h
                && s.state_variant == var
                && s.enabled.load(Ordering::Relaxed)
                && !s.faulted.load(Ordering::Relaxed)
        }) {
            run_one_shot_entry(
                world,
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

fn run_one_shot_entry(
    world: &mut World,
    mod_name: &str,
    sys_name: &str,
    entry_fn: SystemEntryFn,
    queries: &[CompiledQuery],
    resources: &[CompiledResAccess],
    faulted: &AtomicBool,
) {
    let exported = world
        .get_resource::<KalpaHostRegistry>()
        .map(KalpaHostRegistry::exported_snapshot)
        .unwrap_or_default();
    let this_run = world.change_tick();
    let last_run = world.last_change_tick();
    let mut slabs = Vec::new();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name,
            sys_name,
            last_run,
            this_run,
            queries,
            resources,
            exported_fns: &exported,
            faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx_ptr = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<kalpa_abi::SysCtx>();
        // SAFETY: `sys_ctx_ptr` points to a valid `WorkerSysCtx` for this one-shot execution.
        unsafe { entry_fn(sys_ctx_ptr) };
        worker.finish_into(&mut slabs);
        slabs.extend(shared.worker_cmds.into_inner());
    }
    replay_cmd_slabs(world, slabs, 0);
}

#[allow(dead_code)]
fn _unused_types(_: Cow<'static, str>, _: Entity, _: *mut c_void) {}
