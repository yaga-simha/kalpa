//! Quarantined FFI boundary (`ChunkView`, `CmdBuf`, `ModHeap`, `libloading`, `JITModule` lifecycle).

use std::path::Path;

use bevy::prelude::{App, World};
use kalpa_abi::{HandleId, KalpaResult, SystemEntryFn};

use crate::types::{KalpaWorldExt, ModId, ModLoadError, OncePhase};

impl KalpaWorldExt for World {
    fn load_native_dll(
        &mut self,
        _path: &Path,
        _heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        Err(ModLoadError::InitFailed(KalpaResult::ERR_UNSUPPORTED))
    }

    #[cfg(feature = "kratu-jit")]
    fn load_compiled_kratu(
        &mut self,
        _module: kratu::CompiledKratuModule,
        _heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError> {
        Err(ModLoadError::InitFailed(KalpaResult::ERR_UNSUPPORTED))
    }

    fn unload_mod(&mut self, _id: ModId) -> Result<(), ModLoadError> {
        Err(ModLoadError::InitFailed(KalpaResult::ERR_UNSUPPORTED))
    }

    fn enqueue_once_fn(&mut self, _schedule: &str, _phase: OncePhase, _entry: SystemEntryFn) {}
}

pub(crate) fn init_ffi_resources(_app: &mut App) {}

pub(crate) fn run_mod_lifecycle_flush(_world: &mut World) {}

pub(crate) fn run_once_queue(_world: &mut World, _schedule_name: &'static str, _phase: OncePhase) {}

pub(crate) fn once_queue_non_empty(
    _world: &World,
    _schedule_name: &'static str,
    _phase: OncePhase,
) -> bool {
    false
}

pub(crate) fn dispatch_state_transition_systems(
    _world: &mut World,
    _exited: &[(HandleId, u32)],
    _entered: &[(HandleId, u32)],
) {
}
