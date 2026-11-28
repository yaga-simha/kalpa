//! Public safe host runtime types, schedules, POD resources, and extension traits.
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use bevy::ecs::schedule::{InternedSystemSet, ScheduleLabel, SystemSet};
use bevy::prelude::{Component, Resource, Transform};
use kalpa_abi::{HandleId, InlineStr, KalpaResult, SystemEntryFn, TransformLayout};

/// Module verification / trust mode for [`KalpaPlugin`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TrustMode {
    /// Load unsigned local `.kratu` scripts and native `.cdylib` helper modules.
    #[default]
    Normal,
    /// Require valid Ed25519 signatures against the pinned public key.
    #[cfg(feature = "signed-mods")]
    Signed([u8; 32]),
}

/// Top-level Bevy plugin installing the Kalpa scripting runtime.
#[derive(Clone, Debug, Default)]
pub struct KalpaPlugin {
    /// Module trust and signature verification policy.
    pub trust_mode: TrustMode,
}

/// Safe-point schedule inserted immediately after `Last` for module reloads, unloads, and reorders.
#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModLifecycleFlush;

/// Selects which permanent per-schedule `once` anchor runs a one-shot entry point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum OncePhase {
    /// Runs before [`KalpaDynamicSet`].
    Pre,
    /// Runs after [`KalpaDynamicSet`] (default).
    #[default]
    Post,
}

/// System set grouping all dynamically scheduled Kalpa/Kratu systems.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KalpaDynamicSet;

/// Non-generic equivalent of Bevy `DespawnOnExit<S>` (`8 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub struct KalpaDespawnOnExit {
    /// Target dynamic state handle.
    pub state: HandleId,
    /// Variant discriminant whose exit triggers entity despawn.
    pub variant: u32,
}

/// Simulation transport control resource gating `FixedUpdate` / simulation schedules.
#[derive(Resource, Default, Debug, Clone)]
pub struct SimTransport {
    /// When `true`, simulation steps are paused unless `step_once` is set.
    pub paused: bool,
    /// Advances exactly one fixed step when `paused` is `true`, then clears in `Last`.
    pub step_once: bool,
}

/// Per-system runtime enable toggle and ordering metadata in [`ScheduleControl`].
#[derive(Debug, Clone)]
pub struct SystemControlEntry {
    /// Owning module identifier.
    pub mod_id: ModId,
    /// Registered system name.
    pub name: String,
    /// Schedule name (`Update`, `FixedUpdate`, etc.).
    pub schedule_name: String,
    /// Lock-free runtime enable/disable flag.
    pub enabled: Arc<AtomicBool>,
}

/// Host resource controlling runtime system enable toggles and schedule reorders.
#[derive(Resource, Default, Debug, Clone)]
pub struct ScheduleControl {
    /// Registered dynamic system control entries.
    pub entries: Vec<SystemControlEntry>,
    /// Marks that a schedule reorder should be applied at the next [`ModLifecycleFlush`].
    pub pending_reorder: bool,
}

/// Single captured structured log entry stored in [`LogRingBuffer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEntry {
    /// ABI log level (`LOG_LEVEL_*`).
    pub level: u32,
    /// Log target / module tag.
    pub target: String,
    /// Formatted log message.
    pub message: String,
}

/// Fixed-capacity ring buffer (`512` entries) capturing host and guest logs.
#[derive(Resource, Debug, Clone)]
pub struct LogRingBuffer {
    entries: VecDeque<LogEntry>,
    capacity: usize,
}

impl LogRingBuffer {
    /// Default ring capacity (`512`).
    pub const DEFAULT_CAPACITY: usize = 512;

    /// Pushes a log entry, evicting the oldest entry when at capacity.
    pub fn push(&mut self, entry: LogEntry) {
        if self.capacity == 0 {
            return;
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    /// Returns the buffered entries oldest-first.
    pub fn entries(&self) -> &VecDeque<LogEntry> {
        &self.entries
    }

    /// Clears all buffered log entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of entries currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Default for LogRingBuffer {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(Self::DEFAULT_CAPACITY),
            capacity: Self::DEFAULT_CAPACITY,
        }
    }
}

/// Contextual read-only POD time resource refreshed in `First` and `FixedFirst`.
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq)]
pub struct FrameTime {
    /// Frame or fixed-step delta seconds.
    pub dt: f32,
    /// Configured fixed timestep seconds.
    pub fixed_dt: f32,
    /// Total elapsed seconds.
    pub elapsed: f64,
    /// Monotonic frame counter.
    pub frame: u64,
}

/// Read-only POD input snapshot resource refreshed in `PreUpdate`.
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq)]
pub struct InputSnapshot {
    /// 256-bit key-down bitmask.
    pub keys_down: [u64; 4],
    /// 256-bit key-just-pressed bitmask.
    pub keys_just_pressed: [u64; 4],
    /// Mouse button bitmask.
    pub mouse_buttons: u32,
    /// Explicit zero padding.
    pub _pad: u32,
    /// Cursor position in logical pixels.
    pub cursor_pos: [f32; 2],
    /// Per-frame cursor motion delta.
    pub cursor_delta: [f32; 2],
    /// Per-frame mouse wheel scroll delta.
    pub scroll_delta: [f32; 2],
}

/// Host resource wrapping [`TransformLayout`] computed via `offset_of!(Transform, ...)`.
#[derive(Resource, Copy, Clone, Debug, PartialEq, Eq)]
pub struct TransformLayoutRes(pub TransformLayout);

impl Default for TransformLayoutRes {
    fn default() -> Self {
        Self(TransformLayout {
            size: size_of::<Transform>() as u32,
            align: align_of::<Transform>() as u32,
            translation_offset: offset_of!(Transform, translation) as u32,
            rotation_offset: offset_of!(Transform, rotation) as u32,
            scale_offset: offset_of!(Transform, scale) as u32,
            _pad: 0,
        })
    }
}

/// POD entity name component bidirectionally synced with Bevy `Name`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntityName(pub InlineStr<64>);

/// Opaque runtime handle identifying a loaded native DLL or Kratu JIT module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModId(pub u64);

/// Errors returned by [`KalpaWorldExt`] module lifecycle operations.
#[derive(thiserror::Error, Debug)]
pub enum ModLoadError {
    /// Guest `kalpa_abi` version or struct size does not match the host.
    #[error("ABI version mismatch")]
    AbiMismatch,
    /// Dynamic library open or symbol resolution failure.
    #[error("library load error: {0}")]
    Library(String),
    /// Existing dense/sparse component layout changed across reload.
    #[error("schema mismatch on component `{0}`")]
    SchemaMismatch(String),
    /// Ed25519 signature check failed under `TrustMode::Signed`.
    #[error("invalid Ed25519 signature")]
    InvalidSignature,
    /// Module `register_module` / initialization failed with an ABI error code.
    #[error("module init failed: {0:?}")]
    InitFailed(KalpaResult),
    /// Target schedule is currently leased and cannot be mutated immediately.
    #[error("schedule currently leased")]
    ScheduleLeased,
}

/// Default per-module `ModHeap` limit (`16 MiB`).
pub const DEFAULT_MOD_HEAP_LIMIT: usize = 16 * 1024 * 1024;

/// Errors returned by [`KalpaWorldExt::reload_kratu_source`] and live `.kratu` asset reloads.
#[cfg(feature = "kratu-jit")]
#[derive(thiserror::Error, Debug)]
pub enum KratuLoadError {
    /// Parse or semantic analysis produced one or more compiler diagnostics.
    #[error("Kratu compile failed with {} diagnostic(s)", .0.len())]
    Diagnostics(Vec<kratu::Diagnostic>),
    /// Cranelift JIT compilation failed.
    #[error("Kratu JIT error: {0}")]
    Jit(#[from] kratu::KratuError),
    /// Runtime module initialization or swap failed.
    #[error("Kratu module load error: {0}")]
    Load(#[from] ModLoadError),
}

/// Host-side `World` extension trait for loading/unloading modules and queuing `once` functions.
pub trait KalpaWorldExt {
    /// Loads a native `.cdylib` helper module with an isolated `ModHeap` capped at `heap_limit_bytes`.
    fn load_native_dll(
        &mut self,
        path: &Path,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Loads a JIT-compiled Kratu module with a `ModHeap` limit of `heap_limit_bytes`.
    #[cfg(feature = "kratu-jit")]
    fn load_compiled_kratu(
        &mut self,
        module: kratu::CompiledKratuModule,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Parses, analyzes, JIT-compiles, and loads a Kratu source string in one step.
    #[cfg(feature = "kratu-jit")]
    fn reload_kratu_source(
        &mut self,
        source: &str,
        file_name: &str,
        heap_limit_bytes: usize,
    ) -> Result<ModId, KratuLoadError>;

    /// Schedules a loaded module for unload at [`ModLifecycleFlush`].
    fn unload_mod(&mut self, id: ModId) -> Result<(), ModLoadError>;

    /// Enqueues a one-shot function on the permanent `OncePre`/`OncePost` anchor for `schedule`.
    fn enqueue_once_fn(&mut self, schedule: &str, phase: OncePhase, entry: SystemEntryFn);

    /// Re-enqueues all `once` systems declared by currently loaded modules onto `OncePre`/`OncePost`.
    fn trigger_once_systems(&mut self) -> usize;
}

/// Maps `(schedule_name, set_name)` pairs to registered Bevy [`InternedSystemSet`]s for ordering.
#[derive(Resource, Default, Debug)]
pub struct ExternalSetRegistry {
    sets: HashMap<(&'static str, &'static str), InternedSystemSet>,
}

impl ExternalSetRegistry {
    /// Registers an external `SystemSet` under `(schedule_name, name)`.
    pub fn insert(
        &mut self,
        schedule_name: &'static str,
        name: &'static str,
        set: InternedSystemSet,
    ) {
        self.sets.insert((schedule_name, name), set);
    }

    /// Looks up a registered external `SystemSet` by schedule and set name.
    pub fn get(&self, schedule_name: &str, name: &str) -> Option<InternedSystemSet> {
        self.sets.get(&(schedule_name, name)).copied()
    }
}

/// Host-side `App` extension trait for exposing external Bevy `SystemSet`s to Kratu scripts.
pub trait KalpaAppExt {
    /// Registers an external `SystemSet` so dynamic systems can order `before`/`after` it.
    fn register_kalpa_external_set<S: SystemSet + Clone>(
        &mut self,
        schedule_name: &'static str,
        name: &'static str,
        set: S,
    ) -> &mut Self;
}

const _: () = {
    assert!(size_of::<KalpaDespawnOnExit>() == 8 && align_of::<KalpaDespawnOnExit>() == 4);
    assert!(size_of::<FrameTime>() == 24 && align_of::<FrameTime>() == 8);
    assert!(size_of::<InputSnapshot>() == 96 && align_of::<InputSnapshot>() == 8);
};
