//! Quarantined `unsafe` FFI kernel for `kalpa_runtime`.
//!
//! # Intent
//!
//! Confine every line of `unsafe` code in `kalpa_runtime` to this single `< 1,000 LOC` submodule
//! tree while enforcing `#![forbid(unsafe_code)]` across all high-level modules (`assets`,
//! `lifecycle`, `logging`, `states`, `types`).
//!
//! # How It Delivers
//!
//! ```text
//!   Guest Code (`.kratu` Cranelift JIT or native `.cdylib`)
//!       │
//!       ▼  calls into frozen 13-slot C-ABI vtable (Slots 0..=12, strictly `nounwind`)
//!   ┌───────────────────────────────────────────────────────────────────────────┐
//!   │ `host_api.rs` — `HOST_API: KalpaHostApi`                                  │
//!   │   • Slot 0 (`register_module`)  -> 3-step atomic validate/commit/compile  │
//!   │   • Slot 1 (`resolve_handle`)   -> init-time `(kind, name, hash)` lookup  │
//!   │   • Slot 2 (`for_each_chunk`)   -> unified seq / par / message push       │
//!   │   • Slot 4 (`res_ptr`)          -> singleton POD resource / state slot    │
//!   │   • Slot 5 (`entity_get`)       -> O(1) random entity lookup + tick stamp │
//!   │   • Slot 6 (`cmd_flush_or_grow`)-> grows worker-local 16 B `CmdBuf` slab  │
//!   │   • Slots 7..=9 (`mem_*`)       -> `mod_heap.rs` (`TalcLock` `ModHeap`)   │
//!   │   • Slot 11 (`call_exported`)   -> zero-atomic synchronous export call    │
//!   │   • Slot 12 (`log_or_fault`)    -> <= 512 B stack log / fault disarm      │
//!   │   • Slots 3 & 10                -> reserved (return `ERR_UNSUPPORTED`)    │
//!   └──────────────┬─────────────────────────┬──────────────────┬───────────────┘
//!                  │                         │                  │
//!                  ▼                         ▼                  ▼
//!          `registry.rs`              `chunk_push.rs`      `mod_heap.rs`
//!     • 1-based `HandleId`s       • `SharedSysData`      • `TalcLock` v5
//!     • Padding-safe `PodBytes`   • `WorkerSysCtx`       • 64 KiB->limit slabs
//!     • Resource POD migration    • `ChunkView`/`ColView`• O(1) bulk drop
//!     • `DynamicMessageQueues`    • Bevy `summary_tick`
//!     • `RelationEdges`           • 16 B `OwnedCmdSlab`
//!                                            │
//!                                            ▼  deferred `CmdBuf` slabs
//!                                     `cmd_replay.rs`
//!                                 • Bounds-checked `CmdReader` + `TempSlots`
//!                                 • Single-move `insert_by_ids` + `required_comps`
//!                                 • Re-entrant observers (`MAX_OBSERVER_DEPTH = 16`)
//!                                            │
//!                                            ▼  frame end (after `Last`)
//!                                    `lifecycle_ffi.rs`
//!                                 • `KalpaDynamicSystem` (`FilteredAccessSet`)
//!                                 • `ModLifecycleFlush` safe-point + leased guard
//!                                 • In-place `SystemEntryFn` hot-swap (0 rebuild)
//!                                 • Permanent `OncePre`/`OncePost` & `OnEnter`/`OnExit`
//!                                            ▲
//!                                            │  (`#[cfg(feature = "kratu-jit")]`)
//!                                     `jit_loader.rs`
//!                                 • `build_host_schema` + `host_api_syms`
//!                                 • Direct-linked pure math leaves (`sinf`/`cosf`/`quat`)
//!                                 • `JITModule` finalize + `free_memory()` quarantine
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **The 4 opaque context pointers:**
//!   - `*mut LoadCtx` -> stack-resident `LoadCtxData` valid only during `kalpa_module_init` (Slot 0).
//!   - `*const HostCtx` -> heap-pinned `HostCtxData` carrying `faulted` and an RAII-cleared
//!     init-only registry pointer (Slots 1 and 12).
//!   - `*mut SysCtx` -> stack-resident `WorkerSysCtx` per main/worker thread during a single
//!     system, observer, or one-shot invocation (Slots `2..=6` and `11`).
//!   - `*mut ModCtx` -> heap-pinned `ModCtxData` owning the module's isolated `ModHeap` (Slots `7..=9`).
//! - **Mandatory unload / eviction order (strictly at `ModLifecycleFlush`):**
//!   1. Disarm systems, observers, state-transition hooks, `OnceQueues`, and non-reexported exports,
//!      and remove `KalpaModSet(mod_id)` from all 6 dynamic Bevy schedules.
//!   2. Drop `ModHeap` in O(1) (reclaiming all guest slabs while surviving ECS POD entities stay intact).
//!   3. Release executable code memory (`drop(libloading::Library)` + shadow-file cleanup, or
//!      `unsafe { JITModule::free_memory() }`).
//!
//! # Outcomes
//!
//! Safe callers interact solely through `KalpaWorldExt` on `World` without ever handling raw
//! pointers or `unsafe` invariants directly.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Loading a native `.cdylib` helper via KalpaWorldExt (implemented in `ffi`):
//! let mod_id = world.load_native_dll(path, kalpa_runtime::DEFAULT_MOD_HEAP_LIMIT)?;
//! ```

mod chunk_push;
mod cmd_replay;
mod host_api;
#[cfg(feature = "kratu-jit")]
mod jit_loader;
mod lifecycle_ffi;
pub mod mod_heap;
mod registry;
#[cfg(target_arch = "wasm32")]
mod wasm_loader;

#[cfg(any(test, miri, kani))]
mod formal_tests;
#[cfg(test)]
mod tests;

#[cfg(feature = "kratu-jit")]
pub use jit_loader::build_host_schema;
#[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
pub use jit_loader::{host_api_syms, host_api_syms_for_world};

pub(crate) use registry::{
    register_host_disabled_symbol, register_host_entity_event, register_host_external_set,
    register_host_leaf_fn, register_host_message, register_host_opaque_resource,
    register_host_pod_component, register_host_pod_resource, register_host_readonly_component,
    register_host_sparse_component, set_host_symbol_required_feature,
};

#[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
pub(crate) use jit_loader::discard_compiled_kratu;
#[cfg(feature = "kratu-jit")]
pub(crate) use jit_loader::{apply_mir_ui_labels, extract_mir_ui_labels};
#[cfg(feature = "kratu-jit")]
pub(crate) use lifecycle_ffi::{begin_startup_batch, commit_startup_batch, discard_startup_batch};
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
pub(crate) use wasm_loader::drain_wasm_hot_patches;
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
pub use wasm_loader::kalpa_hot_patch_kratu;

use std::path::Path;

use bevy::prelude::{App, Entity, World};
use kalpa_abi::{HandleId, SystemEntryFn};
#[cfg(not(target_arch = "wasm32"))]
use kalpa_abi::{HostCtx, KalpaHostApi, KalpaResult, LoadCtx, ModCtx};

#[cfg(feature = "kratu-jit")]
use crate::types::KratuLoadError;
use crate::types::{KalpaWorldExt, ModId, ModLoadError, OncePhase};

/// C ABI initialization symbol resolved on native `.cdylib` helper modules.
#[cfg(not(target_arch = "wasm32"))]
pub const KALPA_MODULE_INIT_SYMBOL: &[u8] = b"kalpa_module_init\0";

/// Function pointer signature exported as `kalpa_module_init` by native `.cdylib` helper modules.
#[cfg(not(target_arch = "wasm32"))]
pub type ModuleInitFn = unsafe extern "C" fn(
    api: *const KalpaHostApi,
    load_ctx: *mut LoadCtx,
    host_ctx: *const HostCtx,
    mod_ctx: *mut ModCtx,
) -> KalpaResult;

impl KalpaWorldExt for World {
    fn load_native_dll(
        &mut self,
        path: &Path,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        lifecycle_ffi::load_native_dll_impl(self, path, heap_limit_bytes)
    }

    #[cfg(target_arch = "wasm32")]
    fn load_wasm_dll(
        &mut self,
        wasm_bytes: &[u8],
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        wasm_loader::load_wasm_dll_impl(self, wasm_bytes, heap_limit_bytes)
    }

    #[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
    fn load_compiled_kratu(
        &mut self,
        module: kratu::CompiledKratuModule,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        jit_loader::load_compiled_kratu_impl(self, module, heap_limit_bytes)
    }

    #[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
    fn load_compiled_kratu_wasm(
        &mut self,
        module: kratu::CompiledKratuWasm,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        wasm_loader::load_compiled_kratu_wasm_impl(self, module, heap_limit_bytes)
    }

    #[cfg(feature = "kratu-jit")]
    fn reload_kratu_source(
        &mut self,
        source: &str,
        file_name: &str,
        heap_limit_bytes: usize,
    ) -> Result<ModId, KratuLoadError> {
        jit_loader::reload_kratu_source_impl(self, source, file_name, heap_limit_bytes)
    }

    fn unload_mod(&mut self, id: ModId) -> Result<(), ModLoadError> {
        lifecycle_ffi::unload_mod_impl(self, id)
    }

    fn enqueue_once_fn(&mut self, schedule: &str, phase: OncePhase, entry: SystemEntryFn) {
        lifecycle_ffi::enqueue_once_fn_impl(self, schedule, phase, entry);
    }

    fn trigger_once_systems(&mut self) -> usize {
        lifecycle_ffi::trigger_once_systems_impl(self)
    }

    fn trigger_kalpa_entity_event<T: Copy + Send + Sync + 'static>(
        &mut self,
        event_name: &str,
        target: Entity,
        payload: &T,
    ) {
        cmd_replay::trigger_kalpa_entity_event_impl(self, event_name, target, payload);
    }

    fn write_schema_manifest(&self, path: &Path) -> std::io::Result<()> {
        registry::write_schema_manifest_impl(self, path)
    }
}

/// Initializes all FFI runtime resources, built-in handles, and maintenance systems on `app`.
pub(crate) fn init_ffi_resources(app: &mut App) {
    lifecycle_ffi::init_ffi_resources(app);
}

/// Safe-point system executed in `ModLifecycleFlush` to drain queued unloads and schedule reorders.
pub(crate) fn run_mod_lifecycle_flush(world: &mut World) {
    lifecycle_ffi::run_mod_lifecycle_flush(world);
}

/// Drains and executes all one-shot entries queued for `(schedule_name, phase)`.
pub(crate) fn run_once_queue(world: &mut World, schedule_name: &'static str, phase: OncePhase) {
    lifecycle_ffi::run_once_queue_impl(world, schedule_name, phase);
}

/// Run-condition check returning `true` when `(schedule_name, phase)` has pending one-shots.
pub(crate) fn once_queue_non_empty(
    world: &World,
    schedule_name: &'static str,
    phase: OncePhase,
) -> bool {
    lifecycle_ffi::once_queue_non_empty_impl(world, schedule_name, phase)
}

/// Dispatches registered guest `OnExit` and `OnEnter` systems for `exited` and `entered` states.
pub(crate) fn dispatch_state_transition_systems(
    world: &mut World,
    exited: &[(HandleId, u32)],
    entered: &[(HandleId, u32)],
) {
    lifecycle_ffi::dispatch_state_transition_systems_impl(world, exited, entered);
}

/// Triggers Kratu `entity event` observers for `(event_name, target)` with optional bubbling.
pub(crate) fn trigger_kalpa_entity_event_bytes(
    world: &mut World,
    event_name: &str,
    target: Entity,
    payload: &[u8],
    bubble: bool,
) -> bool {
    cmd_replay::trigger_kalpa_entity_event_bytes_impl(world, event_name, target, payload, bubble)
}
