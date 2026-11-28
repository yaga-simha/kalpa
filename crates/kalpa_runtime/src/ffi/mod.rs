//! Quarantined FFI boundary (`ChunkView`, `CmdBuf`, `ModHeap`, `libloading`, `JITModule` lifecycle).

mod chunk_push;
mod cmd_replay;
mod host_api;
#[cfg(feature = "kratu-jit")]
mod jit_loader;
mod lifecycle_ffi;
pub mod mod_heap;
mod registry;

#[cfg(test)]
mod tests;

#[cfg(feature = "kratu-jit")]
pub use jit_loader::{build_host_schema, host_api_syms};

#[cfg(feature = "kratu-jit")]
pub(crate) use jit_loader::discard_compiled_kratu;
#[cfg(feature = "kratu-jit")]
pub(crate) use lifecycle_ffi::{begin_startup_batch, commit_startup_batch, discard_startup_batch};

use std::path::Path;

use bevy::prelude::{App, World};
use kalpa_abi::{HandleId, HostCtx, KalpaHostApi, KalpaResult, LoadCtx, ModCtx, SystemEntryFn};

#[cfg(feature = "kratu-jit")]
use crate::types::KratuLoadError;
use crate::types::{KalpaWorldExt, ModId, ModLoadError, OncePhase};

/// C ABI initialization symbol resolved on native `.cdylib` helper modules.
pub const KALPA_MODULE_INIT_SYMBOL: &[u8] = b"kalpa_module_init\0";

/// Function pointer signature exported as `kalpa_module_init` by native `.cdylib` helper modules.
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

    #[cfg(feature = "kratu-jit")]
    fn load_compiled_kratu(
        &mut self,
        module: kratu::CompiledKratuModule,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        jit_loader::load_compiled_kratu_impl(self, module, heap_limit_bytes)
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
}

pub(crate) fn init_ffi_resources(app: &mut App) {
    lifecycle_ffi::init_ffi_resources(app);
}

pub(crate) fn run_mod_lifecycle_flush(world: &mut World) {
    lifecycle_ffi::run_mod_lifecycle_flush(world);
}

pub(crate) fn run_once_queue(world: &mut World, schedule_name: &'static str, phase: OncePhase) {
    lifecycle_ffi::run_once_queue_impl(world, schedule_name, phase);
}

pub(crate) fn once_queue_non_empty(
    world: &World,
    schedule_name: &'static str,
    phase: OncePhase,
) -> bool {
    lifecycle_ffi::once_queue_non_empty_impl(world, schedule_name, phase)
}

pub(crate) fn dispatch_state_transition_systems(
    world: &mut World,
    exited: &[(HandleId, u32)],
    entered: &[(HandleId, u32)],
) {
    lifecycle_ffi::dispatch_state_transition_systems_impl(world, exited, entered);
}
