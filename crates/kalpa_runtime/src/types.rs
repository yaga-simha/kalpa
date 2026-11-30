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
//! - **ABI-shared POD resources & components:** [`FrameTime`] (`24 B`), [`InputSnapshot`] (`128 B`),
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
use std::sync::atomic::{AtomicBool, AtomicU64};

use bevy::ecs::archetype::Archetype;
use bevy::ecs::schedule::{InternedSystemSet, ScheduleLabel, SystemSet};
use bevy::prelude::{Component, Entity, Resource, Transform};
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

/// System set enclosing [`InputSnapshot`] capture in `PreUpdate`.
///
/// Downstream overlays (such as VEd) order input arbitration `.after(KalpaInputSet).before(KalpaDynamicSet)`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KalpaInputSet;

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
    /// Most recent execution duration in microseconds.
    pub last_duration_us: Arc<AtomicU64>,
    /// Peak observed execution duration in microseconds.
    pub peak_duration_us: Arc<AtomicU64>,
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

    /// Moves all buffered entries into `dst` in oldest-first order without cloning strings.
    pub(crate) fn drain_into(&mut self, dst: &mut Self) {
        if dst.capacity == 0 {
            self.entries.clear();
            return;
        }
        if self.entries.len() >= dst.capacity {
            dst.entries.clear();
            let skip = self.entries.len() - dst.capacity;
            dst.entries.extend(self.entries.drain(..).skip(skip));
            return;
        }
        let overflow = (dst.entries.len() + self.entries.len()).saturating_sub(dst.capacity);
        if overflow > 0 {
            dst.entries.drain(..overflow);
        }
        dst.entries.extend(self.entries.drain(..));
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

impl FrameTime {
    /// Returns `self.elapsed` wrapped modulo `period` in `f64` precision before narrowing to `f32`.
    ///
    /// Returns `0.0` when `period <= 0.0` or `!period.is_finite()`.
    #[inline]
    pub fn wrapped_secs(&self, period: f32) -> f32 {
        if period <= 0.0 || !period.is_finite() {
            return 0.0;
        }
        self.elapsed.rem_euclid(period as f64) as f32
    }
}

/// Read-only POD input snapshot resource (`128 B`, align `8`) refreshed once per frame in `PreUpdate`.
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
    /// Primary gamepad left analog stick axes (`[x, y]` in `-1.0..=1.0`).
    pub gamepad_left_stick: [f32; 2],
    /// Primary gamepad right analog stick axes (`[x, y]` in `-1.0..=1.0`).
    pub gamepad_right_stick: [f32; 2],
    /// Primary gamepad left analog trigger (`LeftTrigger2`, `0.0..=1.0`).
    pub gamepad_left_trigger: f32,
    /// Primary gamepad right analog trigger (`RightTrigger2`, `0.0..=1.0`).
    pub gamepad_right_trigger: f32,
    /// Primary gamepad held-button bitmask (`0..=11`: South, East, West, North, L1, R1, DPadU/D/L/R, Start, Select).
    pub gamepad_buttons: u32,
    /// Primary gamepad just-pressed button bitmask (`0..=11`).
    pub gamepad_just_pressed: u32,
}

/// Host resource wrapping [`TransformLayout`] computed via `offset_of!(Transform, ...)`.
///
/// Exposed to native `.cdylib` modules via Slot 4 (`res_ptr`) under `"TransformLayout"` and used by
/// Kratu JIT schema construction so guests manipulate Bevy's `#[repr(Rust)]` `Transform` safely
/// without relying on hardcoded struct field offsets.
#[repr(transparent)]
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

    /// Loads (or hot-reloads) a pre-compiled `wasm32` `dylink.0` `.wasm` helper module.
    #[cfg(target_arch = "wasm32")]
    fn load_wasm_dll(
        &mut self,
        wasm_bytes: &[u8],
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Loads (or hot-reloads) a pre-compiled Kratu JIT module with a `ModHeap` limit of
    /// `heap_limit_bytes` (native only).
    #[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
    fn load_compiled_kratu(
        &mut self,
        module: kratu::CompiledKratuModule,
        heap_limit_bytes: usize,
    ) -> Result<ModId, ModLoadError>;

    /// Loads (or hot-reloads) a Kratu-emitted WebAssembly module (`wasm32` only).
    #[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
    fn load_compiled_kratu_wasm(
        &mut self,
        module: kratu::CompiledKratuWasm,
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

    /// Triggers a Kratu `entity event` observer targeting `target` with POD `payload`,
    /// replaying any observer-emitted commands synchronously via FIFO breadth-first `cmd_replay`.
    fn trigger_kalpa_entity_event<T: Copy + Send + Sync + 'static>(
        &mut self,
        event_name: &str,
        target: Entity,
        payload: &T,
    );

    /// Serializes active host schemas and `disabled_catalog` to `path` in `kratu::HostSchema`
    /// JSON format (`.kalpa/schema_manifest.json`).
    fn write_schema_manifest(&self, path: &Path) -> std::io::Result<()>;
}

/// Category of a host-exposed ECS item or leaf symbol for disabled-feature catalogs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum KalpaHostItemKind {
    /// Dense or sparse ECS component.
    Component,
    /// Plain POD value struct (`#[repr(C)]`, not an ECS component).
    Struct,
    /// Singleton POD resource.
    Resource,
    /// Non-POD opaque host resource borrowed via Slot 4 `res_ptr`.
    OpaqueResource,
    /// Global observer event.
    Event,
    /// Entity-targeted observer event.
    EntityEvent,
    /// Double-buffered message type.
    Message,
    /// Host Bevy `SystemSet`.
    Set,
    /// Direct-linked C ABI leaf function.
    ExternFn,
}

/// Safe field metadata input passed to [`KalpaAppExt`] registration builders (`#![forbid(unsafe_code)]`).
#[derive(Clone, Debug)]
pub struct KalpaSchemaFieldInput {
    /// Field name.
    pub name: &'static str,
    /// Kratu canonical type name (e.g. `"f32"`, `"vec3"`, `"vec4"`, `"quat"`, `"u8"`, `"u32"`, `"u64"`, `"Entity"`, `"InlineStr<128>"`, `"[vec4;8]"`).
    pub type_name: &'static str,
    /// ABI field type tag (`kalpa_abi::FIELD_TYPE_*`).
    pub type_tag: u32,
    /// Byte offset within the owning struct (`offset_of!`).
    pub offset: u32,
    /// Field byte size.
    pub size: u32,
    /// Field byte alignment.
    pub align: u32,
    /// Whether mutation from Kratu scripts is disallowed.
    pub readonly: bool,
}

/// Safe parameter descriptor for a direct-linked leaf function registered via [`KalpaAppExt::register_kalpa_leaf_fn`].
#[derive(Clone, Debug)]
pub struct KalpaLeafParam {
    /// Kratu canonical type name (e.g. `"vec3"`, `"f32"`, `"SpatialWorld"`).
    pub type_name: &'static str,
    /// Passing convention mode (`0` = `Value`, `1` = `Ref`, `2` = `RefMut`).
    pub mode: u8,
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

    /// Iterates over all registered external `SystemSet` names.
    #[cfg_attr(not(feature = "kratu-jit"), allow(dead_code))]
    pub(crate) fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.sets.keys().map(|&(_, name)| name)
    }
}

/// Host-side [`bevy::prelude::App`] extension trait for exposing host Bevy [`SystemSet`]s,
/// components, resources, events, messages, and pure leaf functions to dynamic guest modules.
pub trait KalpaAppExt {
    /// Registers an external [`SystemSet`] under `(schedule_name, name)` so guest systems can
    /// declare ordering constraints (`before` / `after`) against it.
    fn register_kalpa_external_set<S: SystemSet + Clone>(
        &mut self,
        schedule_name: &'static str,
        name: &'static str,
        set: S,
    ) -> &mut Self;

    /// Registers a dense POD component `T` with its Kratu schema fields and Rust graduation path.
    fn register_kalpa_pod_component<T: Component + Clone + Default + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a read-only Bevy component `T` (does not require `Copy + Default`).
    fn register_kalpa_readonly_component<T: Component + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a sparse POD component `T`.
    fn register_kalpa_sparse_component<T: Component + Copy + Default + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a singleton POD resource `T`.
    fn register_kalpa_pod_resource<T: Resource + Copy + Default + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a non-POD opaque host resource `T` (`COMP_FLAG_OPAQUE_RES`), borrowed via Slot 4 `res_ptr`.
    fn register_kalpa_opaque_resource<T: Resource + 'static>(
        &mut self,
        name: &'static str,
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers an entity-targeted POD event `T` (`COMP_FLAG_ENTITY_EVENT`).
    fn register_kalpa_entity_event<T: Copy + Default + Send + Sync + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a double-buffered POD message `T` (`COMP_FLAG_MESSAGE`).
    fn register_kalpa_message<T: Copy + Default + Send + Sync + 'static>(
        &mut self,
        name: &'static str,
        fields: &[KalpaSchemaFieldInput],
        rust_import_path: &'static str,
        rust_plugin_path: Option<&'static str>,
    ) -> &mut Self;

    /// Registers a direct-linked C-ABI leaf function symbol for Kratu JIT linking and `HostSchema`.
    fn register_kalpa_leaf_fn(
        &mut self,
        path: &'static str,
        symbol: &'static str,
        ptr: *const u8,
        params: &[KalpaLeafParam],
        ret_type_name: &'static str,
        rust_import_path: Option<&'static str>,
    ) -> &mut Self;

    /// Records a disabled feature-gated host symbol in the runtime's `disabled_catalog` for
    /// `.kalpa/schema_manifest.json` and Kratu/LSP diagnostics.
    fn register_kalpa_disabled_symbol(
        &mut self,
        canonical_name: &str,
        kind: KalpaHostItemKind,
        required_feature: &str,
    ) -> &mut Self;

    /// Associates a Cargo `required_feature` label (e.g. `"kalpa/avian3d"`) with a previously
    /// registered host type entry or direct-linked leaf function.
    fn set_kalpa_symbol_required_feature(
        &mut self,
        canonical_name: &str,
        required_feature: &str,
    ) -> &mut Self;
}

// ============================================================================
// Safe Runtime Introspection & Status Types (100% UI-Free)
// ============================================================================

/// Metadata for a single POD field preserved from [`kalpa_abi::FieldDesc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KalpaFieldMeta {
    /// Field identifier.
    pub name: String,
    /// Canonical FNV-1a 64-bit type hash.
    pub type_hash: u64,
    /// ABI field type tag (`kalpa_abi::FIELD_TYPE_*`, `0..=21`).
    pub type_tag: u32,
    /// Byte offset inside the owning component or resource.
    pub offset: u32,
    /// Field byte size.
    pub size: u32,
    /// Human-readable variant names captured for Kratu enums (empty for `.cdylib` or non-enums).
    pub enum_variants: Vec<String>,
}

/// Cached metadata snapshot for one registered Kalpa component, resource, or curated built-in.
#[derive(Clone, Debug)]
pub struct KalpaTypeMeta {
    /// Dense 1-based host handle.
    pub handle: HandleId,
    /// Canonical type name.
    pub name: String,
    /// `true` when registered as a singleton `resource`.
    pub is_resource: bool,
    /// `true` when zero-sized (`size == 0`, i.e., a tag component).
    pub is_tag: bool,
    /// Canonical FNV-1a 64-bit schema hash.
    pub schema_hash: u64,
    /// Byte size (`0` for tags).
    pub size: usize,
    /// Byte alignment (`>= 1`).
    pub align: usize,
    /// Flat field descriptors (`FieldDesc`).
    pub fields: Vec<KalpaFieldMeta>,
    /// Default byte payload (`size` bytes, or empty for zero-sized tags).
    pub default_bytes: Vec<u8>,
}

/// Monotonic revision counter bumped whenever registered Kalpa types or variant labels change.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct KalpaRegistryRevision(pub u64);

/// Structured diagnostic snapshot captured during live `.kratu` asset reloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KratuModuleDiagnostic {
    /// Asset path that failed compilation or loading.
    pub path: String,
    /// Short compiler or load error headline.
    pub message: String,
    /// 1-based source line number if known.
    pub line: Option<u32>,
    /// 1-based source column number if known.
    pub col: Option<u32>,
}

/// Per-asset live compile/LKG status exposed by [`crate::KratuAssetRegistry`].
#[derive(Clone, Debug)]
pub enum KratuAssetStatus {
    /// Latest compile & hot-reload succeeded.
    Loaded {
        /// End-to-end compile duration in milliseconds.
        compile_ms: f64,
        /// Active loaded module handle.
        mod_id: ModId,
    },
    /// Latest compile or load failed; last-known-good module remains active if `lkg_active` is `true`.
    Failed {
        /// `true` when a prior working version of this module is still running.
        lkg_active: bool,
        /// One or more structured diagnostics for the failed reload.
        diagnostics: Vec<KratuModuleDiagnostic>,
    },
}

/// Read-only view of a registered dynamic state or substate machine.
#[derive(Clone, Debug)]
pub struct DynamicStateInfo {
    /// State handle ID.
    pub handle: HandleId,
    /// State name.
    pub name: String,
    /// Optional `(parent_state_handle, required_parent_variant)` for substates.
    pub parent: Option<(HandleId, u32)>,
    /// Total number of declared variants.
    pub variant_count: u32,
    /// Default variant discriminant.
    pub default_variant: u32,
    /// Currently active variant discriminant (`None` if inactive).
    pub current_variant: Option<u32>,
    /// Variant names captured from `MirModule` under `kratu-jit` (empty for `.cdylib`).
    pub variant_names: Vec<String>,
}

/// Read-only summary of a registered `once` system declared by a loaded module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnceSystemInfo {
    /// Owning module ID.
    pub mod_id: ModId,
    /// Owning module name.
    pub mod_name: String,
    /// One-shot system name.
    pub name: String,
    /// Target Bevy schedule name (`"FixedUpdate"`, `"Update"`, etc.).
    pub schedule_name: String,
    /// Anchor phase (`Pre` or `Post`).
    pub phase: OncePhase,
}

/// Zero-allocation [`World`] extension trait for safe UI-free inspection and POD state tuning.
pub trait KalpaInspectorExt {
    /// Returns cached metadata for all registered Kalpa components, resources, and built-ins.
    fn kalpa_types(&self) -> &[KalpaTypeMeta];

    /// Populates `out` with all registered Kalpa [`HandleId`]s present on `entity`.
    fn entity_kalpa_handles_into(&self, entity: Entity, out: &mut Vec<HandleId>);

    /// Populates `out` with all registered Kalpa [`HandleId`]s present on `arch` (`O(archetypes)`).
    fn kalpa_archetype_handles_into(&self, arch: &Archetype, out: &mut Vec<HandleId>);

    /// Copies live POD component bytes for `(entity, handle)` into `buf`, returning its `changed_tick`.
    fn read_pod_component_into(
        &self,
        entity: Entity,
        handle: HandleId,
        buf: &mut Vec<u8>,
    ) -> Option<u32>;

    /// Writes `bytes` into `(entity, handle)` and stamps Bevy `changed_ticks` + dense `summary_tick`.
    fn write_pod_component(
        &mut self,
        entity: Entity,
        handle: HandleId,
        bytes: &[u8],
    ) -> Result<u32, KalpaResult>;

    /// Copies live POD singleton resource bytes for `handle` into `buf`.
    fn read_pod_resource_into(&self, handle: HandleId, buf: &mut Vec<u8>) -> bool;

    /// Overwrites live POD singleton resource bytes for `handle`.
    fn write_pod_resource(&mut self, handle: HandleId, bytes: &[u8]) -> Result<(), KalpaResult>;

    /// Lists all registered dynamic states and substates in deterministic handle order.
    fn list_dynamic_states(&self) -> Vec<DynamicStateInfo>;

    /// Lists all `once` systems declared across currently loaded modules.
    fn list_once_systems(&self) -> Vec<OnceSystemInfo>;
}

// Compile-time ABI layout invariants for every `#[repr(C)]` host POD type.
const _: () = {
    assert!(size_of::<KalpaDespawnOnExit>() == 8 && align_of::<KalpaDespawnOnExit>() == 4);
    assert!(size_of::<FrameTime>() == 24 && align_of::<FrameTime>() == 8);
    assert!(size_of::<InputSnapshot>() == 128 && align_of::<InputSnapshot>() == 8);
    assert!(offset_of!(InputSnapshot, gamepad_left_stick) == 96);
    assert!(offset_of!(InputSnapshot, gamepad_right_stick) == 104);
    assert!(offset_of!(InputSnapshot, gamepad_left_trigger) == 112);
    assert!(offset_of!(InputSnapshot, gamepad_right_trigger) == 116);
    assert!(offset_of!(InputSnapshot, gamepad_buttons) == 120);
    assert!(offset_of!(InputSnapshot, gamepad_just_pressed) == 124);
};
