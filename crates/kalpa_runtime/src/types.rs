//! Public safe host runtime types, schedules, ABI-shared POD resources, and extension traits.
//!
//! # Intent
//!
//! Provide a `#![forbid(unsafe_code)]` surface defining every schedule label, transport control,
//! POD snapshot, error type, and extension trait shared between host Bevy apps and dynamic guest
//! modules.
//!
//! # How It Delivers
//!
//! - **Host orchestration types:** [`KalpaPlugin`], [`ModLifecycleFlush`], [`OncePhase`],
//!   [`KalpaDynamicSet`], [`SimTransport`], [`ScheduleControl`], [`LogRingBuffer`],
//!   [`ExternalSetRegistry`], [`KalpaAppExt`], and [`KalpaWorldExt`].
//! - **ABI-shared POD resources & components:** [`FrameTime`] (`24 B`), [`InputSnapshot`] (`96 B`),
//!   [`TransformLayoutRes`] (`24 B`), [`EntityName`] (`64 B` inline UTF-8), and
//!   [`KalpaDespawnOnExit`] (`8 B`).
//!
//! # Constraints & Order of Operations
//!
//! - Every `#[repr(C)]` POD struct crossing the C-ABI boundary carries explicit padding and a
//!   compile-time `size_of` / `align_of` assertion at the bottom of this file.
//! - Because Bevy's `Transform` is `#[repr(Rust)]`, [`TransformLayoutRes`] publishes its exact
//!   runtime `offset_of!` layout so JIT codegen and `.cdylib` modules manipulate real Bevy
//!   transforms directly with zero shadow copy.
//!
//! # Outcomes
//!
//! Host applications import these types directly without touching `kalpa_runtime::ffi`, while
//! guest modules read/write identical byte layouts across the 13-slot ABI.
//!
//! # Examples
//!
//! Controlling fixed-step simulation playback from a host system:
//!
//! ```rust,ignore
//! fn pause_hotkey(keys: Res<ButtonInput<KeyCode>>, mut transport: ResMut<SimTransport>) {
//!     if keys.just_pressed(KeyCode::Space) {
//!         transport.paused = !transport.paused;
//!     }
//!     if keys.just_pressed(KeyCode::Period) && transport.paused {
//!         transport.step_once = true;
//!     }
//! }
//! ```
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use bevy::ecs::schedule::{InternedSystemSet, ScheduleLabel, SystemSet};
use bevy::prelude::{Component, Resource, Transform};
use kalpa_abi::{HandleId, InlineStr, KalpaResult, SystemEntryFn, TransformLayout};

/// Module verification / trust policy configured on [`KalpaPlugin`].
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub enum TrustMode {
    /// Load unsigned local `.kratu` scripts and native `.cdylib` helper modules.
    #[default]
    Normal,
    /// Require valid Ed25519 signatures against the pinned 32-byte public key.
    #[cfg(feature = "signed-mods")]
    Signed([u8; 32]),
}

/// Top-level Bevy [`bevy::prelude::Plugin`] installing the Kalpa live-scripting runtime.
///
/// # Intent
///
/// Provide a single drop-in plugin that wires Kalpa's FFI resources, permanent `OncePre`/`OncePost`
/// anchors, contextual `FrameTime` and `InputSnapshot` refreshers, bidirectional `EntityName` sync,
/// `DynamicStates`, `KalpaSyncPlugin`, `.kratu`/`.blob` asset loaders, and the post-`Last`
/// [`ModLifecycleFlush`] safe-point schedule.
///
/// # Constraints & Order of Operations
///
/// - Must be added once per `App`; if `AssetPlugin` is installed, add `AssetPlugin` **before**
///   `KalpaPlugin` so `AssetServer` exists when `KalpaPlugin::build` registers `.kratu`/`.blob`
///   loaders.
///
/// # Examples
///
/// ```no_run
/// use bevy::prelude::App;
/// use kalpa_runtime::KalpaPlugin;
///
/// let mut app = App::new();
/// app.add_plugins(KalpaPlugin::default());
/// ```
///
/// See the [`crate::lifecycle`] module documentation for the complete schedule order and resource
/// initialization performed by [`bevy::prelude::Plugin::build`].
#[derive(Clone, Debug, Default)]
pub struct KalpaPlugin {
    /// Module trust and signature verification policy.
    pub trust_mode: TrustMode,
}

/// Safe-point Bevy schedule inserted immediately after `Last` in `MainScheduleOrder`.
///
/// # Intent
///
/// Guarantee that every operation that mutates Bevy schedules or frees guest code/heap memory runs
/// strictly outside active simulation schedules (`Startup`, `PreUpdate`, `FixedUpdate`, `Update`,
/// `PostUpdate`, `Last`).
///
/// # Order of Operations
///
/// 1. `run_mod_lifecycle_flush` drains queued `unload_mod` evictions (disarm -> `ModHeap` drop ->
///    `Library` / `JITModule` free) and applies `ScheduleControl::pending_reorder`.
/// 2. `process_kratu_asset_events` (when `AssetServer` is present) compiles and atomically swaps
///    or rolls back dirty `.kratu` asset cascades.
#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModLifecycleFlush;

/// Selects which permanent per-schedule `once` anchor executes a one-shot entry point.
///
/// # Intent
///
/// Allow live one-shot diagnostics, scene checks, and console commands to run exactly once on a
/// chosen schedule without rebuilding Bevy's schedule graph.
///
/// # How It Delivers
///
/// Each target schedule (`Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`)
/// owns two permanent anchor systems gated by a non-empty queue check:
///
/// ```text
/// [ OncePhase::Pre ] ──► [ KalpaDynamicSet ] ──► [ OncePhase::Post (default) ]
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum OncePhase {
    /// Runs before [`KalpaDynamicSet`] (`once(pre)` in Kratu).
    Pre,
    /// Runs after [`KalpaDynamicSet`] (`once` / `once(post)` in Kratu; default).
    #[default]
    Post,
}

/// System set grouping all dynamically scheduled Kalpa/Kratu systems.
///
/// Used as the ordering anchor for [`OncePhase::Pre`] / [`OncePhase::Post`] systems and gated by
/// [`crate::sim_should_run`] inside `FixedUpdate`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KalpaDynamicSet;

/// Non-generic equivalent of Bevy `DespawnOnExit<S>` (`8 B`, align `4`).
///
/// Evaluated by [`crate::kalpa_state_transition_system`] inside `StateTransition`: any entity
/// bearing this component is despawned as soon as `(state, variant)` exits.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub struct KalpaDespawnOnExit {
    /// Target dynamic state handle registered in [`crate::DynamicStates`].
    pub state: HandleId,
    /// Variant discriminant whose exit triggers entity despawn.
    pub variant: u32,
}

/// Simulation transport control resource gating `FixedUpdate` via [`crate::sim_should_run`].
///
/// Typical host controls bind a pause hotkey to toggle `paused` and a single-step hotkey to set
/// `step_once = true` while paused.
#[derive(Resource, Default, Debug, Clone)]
pub struct SimTransport {
    /// When `true`, simulation steps in `FixedUpdate` are paused unless `step_once` is set.
    pub paused: bool,
    /// Advances exactly one fixed step when `paused` is `true`, then clears automatically in `Last`.
    pub step_once: bool,
}

/// Per-system runtime enable toggle and ordering metadata stored in [`ScheduleControl`].
#[derive(Debug, Clone)]
pub struct SystemControlEntry {
    /// Owning module identifier.
    pub mod_id: ModId,
    /// Registered dynamic system name.
    pub name: String,
    /// Target Bevy schedule name (`"Update"`, `"FixedUpdate"`, etc.).
    pub schedule_name: String,
    /// Lock-free runtime enable/disable flag checked before invoking the guest function pointer.
    pub enabled: Arc<AtomicBool>,
}

/// Host resource controlling runtime system enable toggles and deferred schedule reorders.
#[derive(Resource, Default, Debug, Clone)]
pub struct ScheduleControl {
    /// Registered dynamic system control entries across all loaded modules.
    pub entries: Vec<SystemControlEntry>,
    /// Marks that a schedule reorder should be applied at the next [`ModLifecycleFlush`].
    pub pending_reorder: bool,
}

/// Single captured structured log entry stored in [`LogRingBuffer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEntry {
    /// ABI log level constant (`kalpa_abi::LOG_LEVEL_*`).
    pub level: u32,
    /// Log target / module tag (e.g. `"kalpa::kratu"`).
    pub target: String,
    /// Formatted log message and structured fields.
    pub message: String,
}

/// Fixed-capacity FIFO ring buffer (`512` entries by default) capturing host and guest logs.
///
/// Oldest entries are evicted automatically once capacity is reached so long-running live sessions
/// never grow memory unboundedly.
#[derive(Resource, Debug, Clone)]
pub struct LogRingBuffer {
    entries: VecDeque<LogEntry>,
    capacity: usize,
}

impl LogRingBuffer {
    /// Default ring capacity (`512` entries).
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

    /// Returns the buffered entries in oldest-first order.
    pub fn entries(&self) -> &VecDeque<LogEntry> {
        &self.entries
    }

    /// Clears all buffered log entries while retaining allocated backing storage.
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

/// Contextual read-only POD time resource (`24 B`, align `8`) exposed to guest systems.
///
/// Refreshed in `First` from `Time<Virtual>`, temporarily switched to `Time<Fixed>` during
/// `FixedFirst..FixedLast`, and restored to the virtual snapshot in `FixedLast`. This allows guest
/// systems to read `time.dt` uniformly regardless of whether they run in `Update` or `FixedUpdate`.
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq)]
pub struct FrameTime {
    /// Frame delta seconds (`Update`) or fixed-step delta seconds (`FixedUpdate`).
    pub dt: f32,
    /// Configured fixed timestep seconds (`Time<Fixed>::timestep`).
    pub fixed_dt: f32,
    /// Total elapsed seconds in the active clock context.
    pub elapsed: f64,
    /// Monotonic frame counter incremented once per `First` tick.
    pub frame: u64,
}

/// Read-only POD input snapshot resource (`96 B`, align `8`) refreshed once per frame in `PreUpdate`.
///
/// Keys are packed into two 256-bit bitsets (`[u64; 4]`) using the fixed ABI key-index table in
/// [`crate::lifecycle`], allowing lock-free O(1) bit checks from JIT and `.cdylib` guest systems.
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq)]
pub struct InputSnapshot {
    /// 256-bit key-down bitmask (`bit = key_index`, word `bit / 64`, mask `1 << (bit % 64)`).
    pub keys_down: [u64; 4],
    /// 256-bit key-just-pressed bitmask (set only on the frame the key transitioned down).
    pub keys_just_pressed: [u64; 4],
    /// Mouse button bitmask (`0 = Left`, `1 = Right`, `2 = Middle`, `3 = Back`, `4 = Forward`, `5+ = Other`).
    pub mouse_buttons: u32,
    /// Explicit zero padding keeping `cursor_pos` 8-byte aligned across C/Rust ABIs.
    pub _pad: u32,
    /// Latest window cursor position in logical pixels (`[x, y]`).
    pub cursor_pos: [f32; 2],
    /// Accumulated per-frame cursor motion delta (`[dx, dy]`).
    pub cursor_delta: [f32; 2],
    /// Accumulated per-frame mouse wheel scroll delta (`[x, y]`).
    pub scroll_delta: [f32; 2],
}

/// Host resource wrapping [`TransformLayout`] computed via `offset_of!(Transform, ...)`.
///
/// Exposed to native `.cdylib` modules via Slot 4 (`res_ptr`) under `"TransformLayout"` and used by
/// Kratu JIT schema construction so guests manipulate Bevy's `#[repr(Rust)]` `Transform` safely
/// without relying on hardcoded struct field offsets.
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

/// POD entity name component (`64 B` inline UTF-8) bidirectionally synced with Bevy `Name`.
///
/// Synced in `PostUpdate` using Bevy change detection (`Changed<EntityName>` / `Changed<Name>`)
/// so both host Rust systems and guest Kratu/`.cdylib` systems can name and look up entities by
/// string without heap allocations across FFI.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntityName(pub InlineStr<64>);

/// Opaque runtime handle uniquely identifying a loaded native `.cdylib` or Kratu JIT module.
///
/// An in-place hot-swap (when system topology and accesses are unchanged) preserves the same
/// `ModId`; a topology-changing reload or fresh load allocates a new `ModId`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModId(pub u64);

/// Errors returned by [`KalpaWorldExt`] module lifecycle operations.
#[derive(thiserror::Error, Debug)]
pub enum ModLoadError {
    /// Guest `kalpa_abi` version or `ModuleDesc` struct size does not match the host.
    #[error("ABI version mismatch")]
    AbiMismatch,
    /// Dynamic library open, shadow-copy, or `kalpa_module_init` symbol resolution failure.
    #[error("library load error: {0}")]
    Library(String),
    /// Existing dense or sparse component layout changed across reload.
    ///
    /// Singleton `resource` POD layouts migrate field-wise automatically, whereas multi-archetype
    /// `component` layout changes are rejected until a clean reset.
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

/// Default per-module `ModHeap` allocation cap (`16 MiB`).
pub const DEFAULT_MOD_HEAP_LIMIT: usize = 16 * 1024 * 1024;

/// Errors returned by [`KalpaWorldExt::reload_kratu_source`] and live `.kratu` asset reloads.
///
/// On any variant, the runtime leaves any previously loaded last-known-good module running.
#[cfg(feature = "kratu-jit")]
#[derive(thiserror::Error, Debug)]
pub enum KratuLoadError {
    /// Parse or semantic analysis produced one or more compiler diagnostics.
    #[error("Kratu compile failed with {} diagnostic(s)", .0.len())]
    Diagnostics(Vec<kratu::Diagnostic>),
    /// Cranelift JIT compilation failed.
    #[error("Kratu JIT error: {0}")]
    Jit(#[from] kratu::KratuError),
    /// Runtime module initialization, schema validation, or swap failed.
    #[error("Kratu module load error: {0}")]
    Load(#[from] ModLoadError),
}

/// Host-side [`bevy::prelude::World`] extension trait for managing dynamic modules and `once` queues.
pub trait KalpaWorldExt {
    /// Loads (or hot-reloads) a native `.cdylib` helper module with an isolated `ModHeap` capped at
    /// `heap_limit_bytes`.
    fn load_native_dll(
        &mut self,
        path: &Path,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Loads (or hot-reloads) a pre-compiled Kratu JIT module with a `ModHeap` limit of
    /// `heap_limit_bytes`.
    #[cfg(feature = "kratu-jit")]
    fn load_compiled_kratu(
        &mut self,
        module: kratu::CompiledKratuModule,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Parses, analyzes, JIT-compiles, and loads a `.kratu` source string in one step.
    ///
    /// On failure, any previously running version of the module remains active untouched.
    #[cfg(feature = "kratu-jit")]
    fn reload_kratu_source(
        &mut self,
        source: &str,
        file_name: &str,
        heap_limit_bytes: usize,
    ) -> Result<ModId, KratuLoadError>;

    /// Schedules a loaded module for safe eviction at [`ModLifecycleFlush`] (or immediately if no
    /// simulation schedule is currently leased).
    fn unload_mod(&mut self, id: ModId) -> Result<(), ModLoadError>;

    /// Enqueues a raw one-shot function pointer onto the permanent [`OncePhase::Pre`] or
    /// [`OncePhase::Post`] anchor for `schedule`.
    fn enqueue_once_fn(&mut self, schedule: &str, phase: OncePhase, entry: SystemEntryFn);

    /// Re-enqueues all `once` systems declared by currently loaded modules onto their respective
    /// `OncePre` / `OncePost` anchors, returning the number of systems enqueued.
    fn trigger_once_systems(&mut self) -> usize;
}

/// Registry mapping `(schedule_name, set_name)` pairs to host Bevy [`InternedSystemSet`]s.
///
/// Populated via [`KalpaAppExt::register_kalpa_external_set`] so guest modules can order dynamic
/// systems `before` or `after` host-defined system sets without compile-time Rust coupling.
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

/// Host-side [`bevy::prelude::App`] extension trait for exposing host Bevy [`SystemSet`]s to
/// dynamic guest modules.
pub trait KalpaAppExt {
    /// Registers an external [`SystemSet`] under `(schedule_name, name)` so guest systems can
    /// declare ordering constraints (`before` / `after`) against it.
    fn register_kalpa_external_set<S: SystemSet + Clone>(
        &mut self,
        schedule_name: &'static str,
        name: &'static str,
        set: S,
    ) -> &mut Self;
}

// Compile-time ABI layout invariants for every `#[repr(C)]` host POD type.
const _: () = {
    assert!(size_of::<KalpaDespawnOnExit>() == 8 && align_of::<KalpaDespawnOnExit>() == 4);
    assert!(size_of::<FrameTime>() == 24 && align_of::<FrameTime>() == 8);
    assert!(size_of::<InputSnapshot>() == 96 && align_of::<InputSnapshot>() == 8);
};
