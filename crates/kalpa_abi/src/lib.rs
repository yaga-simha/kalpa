#![no_std]
//! Frozen 13-slot C99/C11 narrow-waist ABI for Kalpa.
//!
//! See `CONTRACTS.md §1` at the workspace root for exact struct layouts, slot
//! signatures, and `CmdOpcode` discriminants.

pub mod cmd;

pub use cmd::*;

use core::{
    ffi::c_void,
    marker::{PhantomData, PhantomPinned},
    mem::{align_of, offset_of, size_of},
};

/// ABI wire version (`0x0001_0000`).
pub const ABI_VERSION: u32 = 0x0001_0000;

/// Permanently frozen `KalpaHostApi` function-pointer slot count (`0..=12`).
pub const KALPA_HOST_API_SLOT_COUNT: usize = 13;

/// High bit flagging an intra-module component index in `ComponentDesc.required_comps`
/// before `register_module` assigns global `HandleId`s.
pub const LOCAL_COMP_HANDLE_BIT: u32 = 1 << 31;

/// Status and error codes returned across the Kalpa C ABI.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KalpaResult(pub u32);

impl KalpaResult {
    /// Operation succeeded.
    pub const OK: Self = Self(0);
    /// Invalid argument passed across the ABI.
    pub const ERR_INVALID_ARG: Self = Self(1);
    /// Unexpected null pointer passed across the ABI.
    pub const ERR_NULL_PTR: Self = Self(2);
    /// Requested handle, symbol, or component was not found.
    pub const ERR_NOT_FOUND: Self = Self(3);
    /// Slab or module heap capacity exhausted.
    pub const ERR_OUT_OF_MEMORY: Self = Self(4);
    /// Component schema hash or layout mismatch on reload.
    pub const ERR_SCHEMA_MISMATCH: Self = Self(5);
    /// Target schedule is currently leased by an active run.
    pub const ERR_SCHEDULE_LEASED: Self = Self(6);
    /// Operation or slot is unsupported in the current runtime configuration.
    pub const ERR_UNSUPPORTED: Self = Self(7);
    /// Module cryptographic signature verification failed.
    pub const ERR_SIGNATURE_INVALID: Self = Self(8);
    /// Guest module triggered an unrecoverable runtime fault.
    pub const ERR_FAULT: Self = Self(9);
}

macro_rules! opaque_ctx {
    ($($name:ident => $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            #[repr(C)]
            pub struct $name {
                _private: [u8; 0],
                _marker: PhantomData<(*mut u8, PhantomPinned)>,
            }
        )*
    };
}

opaque_ctx!(
    LoadCtx => "Opaque host-owned module registration context (Slot 0).",
    HostCtx => "Opaque host-owned general service context (Slots 1 and 12).",
    SysCtx => "Opaque host-owned per-system/per-worker execution context (Slots 2..=6, 11).",
    ModCtx => "Opaque host-owned per-module context (Slots 7..=10).",
);

/// Borrowed UTF-8 string slice passed across the C ABI.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StrView {
    /// Pointer to UTF-8 bytes (may be null only when `len == 0`).
    pub ptr: *const u8,
    /// Byte length of the string.
    pub len: usize,
}

impl StrView {
    /// Empty string view.
    pub const EMPTY: Self = Self {
        ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(),
        len: 0,
    };

    /// Creates a `StrView` from a `'static` string literal.
    pub const fn from_static(s: &'static str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    /// Creates a `StrView` from raw pointer and byte length.
    pub const fn from_raw(ptr: *const u8, len: usize) -> Self {
        Self { ptr, len }
    }
}

impl Default for StrView {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Fixed-capacity POD UTF-8 string.
///
/// INVARIANT: `N` MUST be a multiple of 4 (e.g. 32, 64, 128) so `size_of == 4 + N` with zero padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct InlineStr<const N: usize> {
    /// Active byte length (`<= N`).
    pub len: u32,
    /// UTF-8 byte buffer (zero-padded beyond `len`).
    pub bytes: [u8; N],
}

impl<const N: usize> InlineStr<N> {
    /// Creates an empty `InlineStr`.
    pub const fn new() -> Self {
        Self {
            len: 0,
            bytes: [0u8; N],
        }
    }

    /// Creates an `InlineStr` from `s`, truncating cleanly on a UTF-8 char boundary if longer than `N`.
    pub fn from_str_trunc(s: &str) -> Self {
        let mut out = Self::new();
        let mut end = s.len().min(N);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        let src = s.as_bytes();
        let mut i = 0;
        while i < end {
            out.bytes[i] = src[i];
            i += 1;
        }
        out.len = end as u32;
        out
    }

    /// Returns the valid UTF-8 prefix currently stored in this buffer.
    pub fn as_str(&self) -> &str {
        let len = (self.len as usize).min(N);
        let slice = &self.bytes[..len];
        match core::str::from_utf8(slice) {
            Ok(s) => s,
            Err(err) => core::str::from_utf8(&slice[..err.valid_up_to()]).unwrap_or(""),
        }
    }
}

impl<const N: usize> Default for InlineStr<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// 1-based dense host handle (`0` = invalid).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct HandleId(pub u32);

impl HandleId {
    /// Invalid / unassigned handle sentinel.
    pub const INVALID: Self = Self(0);
}

/// Exact Bevy `Entity::to_bits()` representation (`0` = invalid / null sentinel).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct EntityBits(pub u64);

impl EntityBits {
    /// Invalid / null entity sentinel.
    pub const INVALID: Self = Self(0);
}

/// Runtime layout descriptor for host-native `#[repr(Rust)]` `Transform`.
///
/// Exposed to helper DLLs as a built-in read-only POD resource (Slot 4 `res_ptr`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformLayout {
    /// `size_of::<Transform>()` in bytes.
    pub size: u32,
    /// `align_of::<Transform>()` in bytes.
    pub align: u32,
    /// Byte offset of `translation: Vec3`.
    pub translation_offset: u32,
    /// Byte offset of `rotation: Quat`.
    pub rotation_offset: u32,
    /// Byte offset of `scale: Vec3`.
    pub scale_offset: u32,
    /// Explicit zero padding for 8-byte multiple size (`24 B`).
    pub _pad: u32,
}

// --- Query / Column / Execution Flags ---

/// Query column read access.
pub const COL_FLAG_READ: u32 = 1 << 0;
/// Query column write access.
pub const COL_FLAG_WRITE: u32 = 1 << 1;
/// Query column untracked access (suppresses automatic change detection).
pub const COL_FLAG_UNTRACKED: u32 = 1 << 2;
/// Query column backed by sparse-set storage.
pub const COL_FLAG_SPARSE: u32 = 1 << 3;
/// Optional query column (`ptr` may be null if absent on an archetype).
pub const COL_FLAG_OPTIONAL: u32 = 1 << 4;

/// Query term `With<T>` filter (no data access).
pub const TERM_FILTER_WITH: u32 = 1 << 8;
/// Query term `Without<T>` exclusion filter.
pub const TERM_FILTER_WITHOUT: u32 = 1 << 9;
/// Query term `Changed<T>` change-detection filter.
pub const TERM_FILTER_CHANGED: u32 = 1 << 10;
/// Query term `Added<T>` addition-detection filter.
pub const TERM_FILTER_ADDED: u32 = 1 << 11;

/// Standard ECS archetype/sparse query.
pub const QUERY_KIND_ECS: u32 = 0;
/// Contiguous double-buffered message queue slice query.
pub const QUERY_KIND_MESSAGE: u32 = 1 << 0;

/// Sequential push iteration on the calling thread.
pub const FOR_EACH_SEQ: u32 = 0;
/// Parallel push iteration across host `ComputeTaskPool`.
pub const FOR_EACH_PAR: u32 = 1 << 0;
/// Early-exit control bit in `ChunkCallbackFn -> u64` (bits `0..=62` remain dirty column flags).
pub const CHUNK_STOP: u64 = 1 << 63;

// --- Component, Resolve, System, Observer & Log Constants ---

/// Dense table-stored component (`ComponentDesc.flags`).
pub const COMP_FLAG_DENSE: u32 = 0;
/// Sparse-set component (`ComponentDesc.flags`).
pub const COMP_FLAG_SPARSE: u32 = 1 << 0;
/// Singleton POD resource (`ComponentDesc.flags`).
pub const COMP_FLAG_RESOURCE: u32 = 1 << 1;
/// Global observer event (`ComponentDesc.flags`).
pub const COMP_FLAG_GLOBAL_EVENT: u32 = 1 << 2;
/// Buffered message type (`ComponentDesc.flags`).
pub const COMP_FLAG_MESSAGE: u32 = 1 << 3;
/// Entity relation edge (`ComponentDesc.flags`).
pub const COMP_FLAG_RELATION: u32 = 1 << 4;
/// Dynamic state machine declaration (`ComponentDesc.flags`).
pub const COMP_FLAG_STATE: u32 = 1 << 5;
/// Entity-targeted observer event (`ComponentDesc.flags`).
pub const COMP_FLAG_ENTITY_EVENT: u32 = 1 << 6;

/// Resolve a component handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_COMP: u32 = 0;
/// Resolve a resource handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_RES: u32 = 1;
/// Resolve an event handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_EVENT: u32 = 2;
/// Resolve a message handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_MSG: u32 = 3;
/// Resolve a relation handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_REL: u32 = 4;
/// Resolve a state handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_STATE: u32 = 5;
/// Resolve an exported function handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_FN: u32 = 6;

/// Trace log level (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_TRACE: u32 = 0;
/// Debug log level (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_DEBUG: u32 = 1;
/// Info log level (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_INFO: u32 = 2;
/// Warn log level (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_WARN: u32 = 3;
/// Error log level (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_ERROR: u32 = 4;
/// Module fault signal (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_FAULT: u32 = 0xFF;

/// Field type tag: `bool`.
pub const FIELD_TYPE_BOOL: u32 = 0;
/// Field type tag: `u8`.
pub const FIELD_TYPE_U8: u32 = 1;
/// Field type tag: `i8`.
pub const FIELD_TYPE_I8: u32 = 2;
/// Field type tag: `u16`.
pub const FIELD_TYPE_U16: u32 = 3;
/// Field type tag: `i16`.
pub const FIELD_TYPE_I16: u32 = 4;
/// Field type tag: `u32`.
pub const FIELD_TYPE_U32: u32 = 5;
/// Field type tag: `i32`.
pub const FIELD_TYPE_I32: u32 = 6;
/// Field type tag: `u64`.
pub const FIELD_TYPE_U64: u32 = 7;
/// Field type tag: `i64`.
pub const FIELD_TYPE_I64: u32 = 8;
/// Field type tag: `f32`.
pub const FIELD_TYPE_F32: u32 = 9;
/// Field type tag: `f64`.
pub const FIELD_TYPE_F64: u32 = 10;
/// Field type tag: `vec2`.
pub const FIELD_TYPE_VEC2: u32 = 11;
/// Field type tag: `vec3`.
pub const FIELD_TYPE_VEC3: u32 = 12;
/// Field type tag: `vec4`.
pub const FIELD_TYPE_VEC4: u32 = 13;
/// Field type tag: `quat`.
pub const FIELD_TYPE_QUAT: u32 = 14;
/// Field type tag: `mat4`.
pub const FIELD_TYPE_MAT4: u32 = 15;
/// Field type tag: `Entity`.
pub const FIELD_TYPE_ENTITY: u32 = 16;
/// Field type tag: `InlineStr<N>`.
pub const FIELD_TYPE_INLINE_STR: u32 = 17;
/// Field type tag: fixed array `[T; N]`.
pub const FIELD_TYPE_ARRAY: u32 = 18;
/// Field type tag: nested POD struct.
pub const FIELD_TYPE_STRUCT: u32 = 19;
/// Field type tag: POD enum.
pub const FIELD_TYPE_ENUM: u32 = 20;
/// Field type tag: POD `Option<T>`.
pub const FIELD_TYPE_OPTION: u32 = 21;

/// Hint that the system may execute with `FOR_EACH_PAR`.
pub const SYS_FLAG_PARALLEL: u32 = 1 << 0;
/// Queue one-shot system on the `OncePost` anchor (after `KalpaDynamicSet`).
pub const SYS_FLAG_ONCE_POST: u32 = 1 << 1;
/// Queue one-shot system on the `OncePre` anchor (before `KalpaDynamicSet`).
pub const SYS_FLAG_ONCE_PRE: u32 = 1 << 2;

/// Reserved observer template flag.
pub const OBS_FLAG_TEMPLATE: u32 = 1 << 0;
/// Lifecycle observer triggered on Bevy `Add<C>`.
pub const OBS_FLAG_ON_ADD: u32 = 1 << 1;
/// Lifecycle observer triggered on Bevy `Remove<C>`.
pub const OBS_FLAG_ON_REMOVE: u32 = 1 << 2;

// --- Chunk & Command Buffer Views ---

/// Single query column view (`32 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ColView {
    /// Dense base pointer (or `*const *mut u8` gather array when `COL_FLAG_SPARSE`); null if absent `OPTIONAL`.
    pub ptr: *mut u8,
    /// Added-tick array pointer (null unless `TERM_FILTER_ADDED`).
    pub added_ticks: *const u32,
    /// Changed-tick array pointer (null unless `COL_FLAG_WRITE` or `TERM_FILTER_CHANGED`).
    pub changed_ticks: *mut u32,
    /// Element byte stride.
    pub stride: u32,
    /// `COL_FLAG_* | TERM_FILTER_*` flags.
    pub flags: u32,
}

/// 16-byte-aligned host-arena command buffer slab (`24 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdBuf {
    /// 16-byte-aligned host-arena slab base pointer.
    pub ptr: *mut u8,
    /// Current byte offset written (always 16-byte aligned between records).
    pub cursor: usize,
    /// Total slab byte capacity.
    pub cap: usize,
}

/// Cache-line-sized query chunk passed to `ChunkCallbackFn` (`64 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ChunkView {
    /// Thread-safe per-worker `SysCtx` for nested host calls.
    pub sys_ctx: *mut SysCtx,
    /// Contiguous `EntityBits` slice (null for `QUERY_KIND_MESSAGE`).
    pub entities: *const EntityBits,
    /// Pointer to `col_count` `ColView` entries (`col_count <= 63`).
    pub cols: *const ColView,
    /// Thread-local 16-byte-aligned `CmdBuf` slab.
    pub cmd_buf: *mut CmdBuf,
    /// Row count in this chunk.
    pub len: usize,
    /// Column count (`<= 63`).
    pub col_count: u32,
    /// System `last_run` tick value.
    pub last_run_tick: u32,
    /// System `this_run` tick value.
    pub this_run_tick: u32,
    /// Chunk metadata flags (`QUERY_KIND_MESSAGE`, etc.).
    pub flags: u32,
    /// Reserved pull-path dirty mask.
    pub dirty_col_mask: u64,
}

// --- Callback Typedefs ---

/// Callback invoked by the host for each chunk during Slot 2 (`for_each_chunk`).
///
/// Returns a bitmask of modified columns (`0..=62`) OR'd optionally with [`CHUNK_STOP`].
///
/// # Safety
/// - `chunk` MUST point to a valid, host-initialized [`ChunkView`] for the duration of the call.
/// - `user_data` MUST be valid for whatever contract the caller of `for_each_chunk` established.
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type ChunkCallbackFn =
    unsafe extern "C" fn(chunk: *const ChunkView, user_data: *mut c_void) -> u64;

/// Callback executed on a host background pool during Slot 10 (`spawn_task`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned [`ModCtx`] for the task's lifetime.
/// - `args_ptr` MUST be valid for `args_len` readable bytes (or null if `args_len == 0`).
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type TaskFn = unsafe extern "C" fn(mod_ctx: *mut ModCtx, args_ptr: *const u8, args_len: usize);

/// System entry callback invoked by the Bevy scheduler for each dynamic system.
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`] scoped to the current system execution.
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type SystemEntryFn = unsafe extern "C" fn(sys_ctx: *mut SysCtx);

/// Observer entry callback invoked on immediate `Event` / `EntityEvent` triggers.
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`].
/// - `event_ptr` MUST be valid for `event_len` readable bytes (or null if `event_len == 0`).
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type ObserverEntryFn = unsafe extern "C" fn(
    sys_ctx: *mut SysCtx,
    target: EntityBits,
    event_ptr: *const u8,
    event_len: usize,
);

/// Exported cross-module or helper DLL function invoked via Slot 11 (`call_exported`).
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`].
/// - `args_ptr` MUST be valid for `args_len` readable bytes (or null if `args_len == 0`).
/// - `ret_ptr` MUST be valid for `ret_cap` writable bytes (or null if `ret_cap == 0`).
/// - `out_ret_len` MUST be null or valid for writing a single `usize`.
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type ExportedEntryFn = unsafe extern "C" fn(
    sys_ctx: *mut SysCtx,
    args_ptr: *const u8,
    args_len: usize,
    ret_ptr: *mut u8,
    ret_cap: usize,
    out_ret_len: *mut usize,
) -> KalpaResult;

// --- Declarative Module Registration Descriptors ---

/// POD struct/component field descriptor (`40 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FieldDesc {
    /// Field identifier.
    pub name: StrView,
    /// FNV-1a 64-bit hash of the canonical recursive Kratu type.
    pub type_hash: u64,
    /// Primitive/compound field type tag (`FIELD_TYPE_*`, `0..=21`).
    pub type_tag: u32,
    /// Byte offset within the parent POD type.
    pub offset: u32,
    /// Byte size of the field.
    pub size: u32,
    /// Alignment of the field in bytes.
    pub align: u32,
}

/// Component, resource, event, message, or relation descriptor (`64 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ComponentDesc {
    /// Canonical component/type name.
    pub name: StrView,
    /// Schema fingerprint across layout and fields.
    pub schema_hash: u64,
    /// Pointer to `field_count` [`FieldDesc`] entries.
    pub fields: *const FieldDesc,
    /// Optional default byte image (`size` bytes, or null for zero-init / ZST).
    pub default_bytes: *const u8,
    /// Pointer to `required_count` required component handles (may set [`LOCAL_COMP_HANDLE_BIT`]).
    pub required_comps: *const HandleId,
    /// Byte size (`0` for tag/marker types).
    pub size: u32,
    /// Alignment in bytes (`>= 1`).
    pub align: u32,
    /// `COMP_FLAG_*` bitmask.
    pub flags: u32,
    /// Number of fields in `fields`.
    pub field_count: u16,
    /// Number of entries in `required_comps`.
    pub required_count: u16,
}

/// Dynamic state or substate machine descriptor (`48 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StateDesc {
    /// State enum name.
    pub name: StrView,
    /// Parent state name for substates, or empty for root states.
    pub parent_state: StrView,
    /// Parent variant discriminant when `parent_state` is non-empty.
    pub parent_variant: u32,
    /// Total number of enum variants.
    pub variant_count: u32,
    /// Initial default variant discriminant.
    pub default_variant: u32,
    /// Explicit zero padding (`48 B`).
    pub _pad: u32,
}

/// Single query term descriptor (`8 B`, align `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryTermDesc {
    /// Target component or message handle.
    pub component: HandleId,
    /// `COL_FLAG_* | TERM_FILTER_*` flags.
    pub flags: u32,
}

/// Query descriptor (`16 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryDesc {
    /// Pointer to `term_count` [`QueryTermDesc`] entries.
    pub terms: *const QueryTermDesc,
    /// Number of query terms.
    pub term_count: u32,
    /// `QUERY_KIND_ECS` or `QUERY_KIND_MESSAGE`.
    pub flags: u32,
}

/// Resource access declaration for Bevy `FilteredAccessSet` soundness (`8 B`, align `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ResourceAccessDesc {
    /// Target resource handle.
    pub handle: HandleId,
    /// `COL_FLAG_READ` or `COL_FLAG_WRITE`.
    pub flags: u32,
}

/// Dynamic system registration descriptor (`128 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SystemDesc {
    /// System name.
    pub name: StrView,
    /// Target schedule (`Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter`, `OnExit`).
    pub schedule_name: StrView,
    /// Optional enclosing system set name.
    pub set_name: StrView,
    /// Optional ordering constraint (`before` set).
    pub before_set: StrView,
    /// Optional ordering constraint (`after` set).
    pub after_set: StrView,
    /// System entry function pointer.
    pub entry_fn: Option<SystemEntryFn>,
    /// Pointer to `query_count` [`QueryDesc`] entries.
    pub queries: *const QueryDesc,
    /// Pointer to `res_count` [`ResourceAccessDesc`] entries.
    pub resources: *const ResourceAccessDesc,
    /// Target state handle when `schedule_name` is `OnEnter` or `OnExit`.
    pub schedule_state_handle: HandleId,
    /// Target state variant when `schedule_name` is `OnEnter` or `OnExit`.
    pub schedule_state_variant: u32,
    /// Conditional `run_if(in_state)` state handle (`0` if unconditional).
    pub when_state_handle: HandleId,
    /// Conditional `run_if(in_state)` state variant.
    pub when_state_variant: u32,
    /// Number of declared queries.
    pub query_count: u16,
    /// Number of declared resource accesses.
    pub res_count: u16,
    /// `SYS_FLAG_*` flags.
    pub flags: u32,
}

/// Dynamic observer registration descriptor (`64 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ObserverDesc {
    /// Observer name.
    pub name: StrView,
    /// Target event or component handle (for `OBS_FLAG_ON_ADD` / `OBS_FLAG_ON_REMOVE`).
    pub event_handle: HandleId,
    /// Number of declared queries.
    pub query_count: u32,
    /// Target entity (`0` = global observer).
    pub target_entity: EntityBits,
    /// Observer entry function pointer.
    pub entry_fn: Option<ObserverEntryFn>,
    /// Pointer to `query_count` [`QueryDesc`] entries.
    pub queries: *const QueryDesc,
    /// Pointer to `res_count` [`ResourceAccessDesc`] entries.
    pub resources: *const ResourceAccessDesc,
    /// Number of declared resource accesses.
    pub res_count: u32,
    /// `OBS_FLAG_*` flags.
    pub flags: u32,
}

/// Exported cross-module callable function descriptor (`32 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ExportedFnDesc {
    /// Exported symbol name.
    pub name: StrView,
    /// Signature hash for validation.
    pub sig_hash: u64,
    /// Entry point callback.
    pub func: Option<ExportedEntryFn>,
}

/// Top-level declarative module descriptor passed to Slot 0 (`88 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ModuleDesc {
    /// `size_of::<ModuleDesc>()` (`88`).
    pub struct_size: u32,
    /// [`ABI_VERSION`].
    pub abi_version: u32,
    /// Module name.
    pub name: StrView,
    /// Pointer to `component_count` [`ComponentDesc`] entries.
    pub components: *const ComponentDesc,
    /// Number of declared components/resources/events/messages/relations.
    pub component_count: u32,
    /// Number of declared state machines.
    pub state_count: u32,
    /// Pointer to `state_count` [`StateDesc`] entries.
    pub states: *const StateDesc,
    /// Pointer to `system_count` [`SystemDesc`] entries.
    pub systems: *const SystemDesc,
    /// Number of declared systems.
    pub system_count: u32,
    /// Number of declared observers.
    pub observer_count: u32,
    /// Pointer to `observer_count` [`ObserverDesc`] entries.
    pub observers: *const ObserverDesc,
    /// Pointer to `export_count` [`ExportedFnDesc`] entries.
    pub exports: *const ExportedFnDesc,
    /// Number of exported functions.
    pub export_count: u32,
    /// Explicit zero padding (`88 B`).
    pub _pad: u32,
}

/// Permanently frozen 13-slot host function table (`0..=12`, `112 B` on 64-bit, align `8`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct KalpaHostApi {
    /// `size_of::<KalpaHostApi>()` (`112`).
    pub struct_size: u32,
    /// [`ABI_VERSION`].
    pub abi_version: u32,
    /// Slot 0: Declarative module registration.
    pub register_module: Option<
        unsafe extern "C" fn(load_ctx: *mut LoadCtx, desc: *const ModuleDesc) -> KalpaResult,
    >,
    /// Slot 1: Init-time name/hash -> dense `HandleId` lookup (`RESOLVE_KIND_*`).
    pub resolve_handle: Option<
        unsafe extern "C" fn(
            host_ctx: *const HostCtx,
            kind: u32,
            name: StrView,
            expected_hash: u64,
            out_id: *mut HandleId,
        ) -> KalpaResult,
    >,
    /// Slot 2: Unified sequential (`FOR_EACH_SEQ`) and parallel (`FOR_EACH_PAR`) chunk push.
    pub for_each_chunk: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            flags: u32,
            cb: ChunkCallbackFn,
            user_data: *mut c_void,
        ) -> KalpaResult,
    >,
    /// Slot 3: Reserved pull-iterator slot (`ERR_UNSUPPORTED` in Run 1).
    pub iter_next_chunk: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            out_chunk: *mut ChunkView,
        ) -> KalpaResult,
    >,
    /// Slot 4: Declared POD singleton resource pointer lookup.
    pub res_ptr:
        Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, res_idx: u32, is_mut: u8) -> *mut u8>,
    /// Slot 5: O(1) random entity component lookup (`is_mut = 1` stamps dirty ticks).
    pub entity_get: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            entity: EntityBits,
            term_idx: u32,
            is_mut: u8,
        ) -> *mut u8,
    >,
    /// Slot 6: Grow or flush thread-local 16-byte-aligned `CmdBuf` slab.
    pub cmd_flush_or_grow: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            cmd_buf: *mut CmdBuf,
            min_bytes: usize,
        ) -> KalpaResult,
    >,
    /// Slot 7: Per-module isolated heap allocation.
    pub mem_alloc:
        Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, size: usize, align: usize) -> *mut u8>,
    /// Slot 8: Per-module isolated heap reallocation.
    pub mem_realloc: Option<
        unsafe extern "C" fn(
            mod_ctx: *mut ModCtx,
            ptr: *mut u8,
            old_size: usize,
            align: usize,
            new_size: usize,
        ) -> *mut u8,
    >,
    /// Slot 9: Per-module isolated heap deallocation.
    pub mem_dealloc:
        Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, ptr: *mut u8, size: usize, align: usize)>,
    /// Slot 10: Reserved async task-pool slot (`ERR_UNSUPPORTED` in Run 1).
    pub spawn_task: Option<
        unsafe extern "C" fn(
            mod_ctx: *mut ModCtx,
            pool_kind: u32,
            task_fn: TaskFn,
            args_ptr: *const u8,
            args_len: usize,
        ) -> KalpaResult,
    >,
    /// Slot 11: Synchronous cross-module / helper DLL call (zero per-call atomics).
    pub call_exported: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            fn_handle: HandleId,
            args_ptr: *const u8,
            args_len: usize,
            ret_ptr: *mut u8,
            ret_cap: usize,
            out_ret_len: *mut usize,
        ) -> KalpaResult,
    >,
    /// Slot 12: Structured tracing log (`LOG_LEVEL_*`) or fault trigger (`LOG_LEVEL_FAULT`).
    pub log_or_fault: Option<
        unsafe extern "C" fn(host_ctx: *const HostCtx, level: u32, target: StrView, msg: StrView),
    >,
}

// --- Compile-Time Wire Layout Assertions ---

const _: () = {
    assert!(size_of::<StrView>() == 16 && align_of::<StrView>() == 8);
    assert!(offset_of!(StrView, ptr) == 0 && offset_of!(StrView, len) == 8);

    assert!(size_of::<InlineStr<32>>() == 36 && align_of::<InlineStr<32>>() == 4);
    assert!(size_of::<InlineStr<64>>() == 68 && align_of::<InlineStr<64>>() == 4);
    assert!(size_of::<InlineStr<128>>() == 132 && align_of::<InlineStr<128>>() == 4);
    assert!(offset_of!(InlineStr<64>, len) == 0 && offset_of!(InlineStr<64>, bytes) == 4);

    assert!(size_of::<HandleId>() == 4 && align_of::<HandleId>() == 4);
    assert!(size_of::<EntityBits>() == 8 && align_of::<EntityBits>() == 8);

    assert!(size_of::<TransformLayout>() == 24 && align_of::<TransformLayout>() == 4);
    assert!(offset_of!(TransformLayout, size) == 0);
    assert!(offset_of!(TransformLayout, align) == 4);
    assert!(offset_of!(TransformLayout, translation_offset) == 8);
    assert!(offset_of!(TransformLayout, rotation_offset) == 12);
    assert!(offset_of!(TransformLayout, scale_offset) == 16);
    assert!(offset_of!(TransformLayout, _pad) == 20);

    assert!(size_of::<ColView>() == 32 && align_of::<ColView>() == 8);
    assert!(offset_of!(ColView, ptr) == 0);
    assert!(offset_of!(ColView, added_ticks) == 8);
    assert!(offset_of!(ColView, changed_ticks) == 16);
    assert!(offset_of!(ColView, stride) == 24);
    assert!(offset_of!(ColView, flags) == 28);

    assert!(size_of::<CmdBuf>() == 24 && align_of::<CmdBuf>() == 8);
    assert!(offset_of!(CmdBuf, ptr) == 0);
    assert!(offset_of!(CmdBuf, cursor) == 8);
    assert!(offset_of!(CmdBuf, cap) == 16);

    assert!(size_of::<ChunkView>() == 64 && align_of::<ChunkView>() == 8);
    assert!(offset_of!(ChunkView, sys_ctx) == 0);
    assert!(offset_of!(ChunkView, entities) == 8);
    assert!(offset_of!(ChunkView, cols) == 16);
    assert!(offset_of!(ChunkView, cmd_buf) == 24);
    assert!(offset_of!(ChunkView, len) == 32);
    assert!(offset_of!(ChunkView, col_count) == 40);
    assert!(offset_of!(ChunkView, last_run_tick) == 44);
    assert!(offset_of!(ChunkView, this_run_tick) == 48);
    assert!(offset_of!(ChunkView, flags) == 52);
    assert!(offset_of!(ChunkView, dirty_col_mask) == 56);

    assert!(size_of::<FieldDesc>() == 40 && align_of::<FieldDesc>() == 8);
    assert!(offset_of!(FieldDesc, name) == 0);
    assert!(offset_of!(FieldDesc, type_hash) == 16);
    assert!(offset_of!(FieldDesc, type_tag) == 24);
    assert!(offset_of!(FieldDesc, offset) == 28);
    assert!(offset_of!(FieldDesc, size) == 32);
    assert!(offset_of!(FieldDesc, align) == 36);

    assert!(size_of::<ComponentDesc>() == 64 && align_of::<ComponentDesc>() == 8);
    assert!(offset_of!(ComponentDesc, name) == 0);
    assert!(offset_of!(ComponentDesc, schema_hash) == 16);
    assert!(offset_of!(ComponentDesc, fields) == 24);
    assert!(offset_of!(ComponentDesc, default_bytes) == 32);
    assert!(offset_of!(ComponentDesc, required_comps) == 40);
    assert!(offset_of!(ComponentDesc, size) == 48);
    assert!(offset_of!(ComponentDesc, align) == 52);
    assert!(offset_of!(ComponentDesc, flags) == 56);
    assert!(offset_of!(ComponentDesc, field_count) == 60);
    assert!(offset_of!(ComponentDesc, required_count) == 62);

    assert!(size_of::<StateDesc>() == 48 && align_of::<StateDesc>() == 8);
    assert!(offset_of!(StateDesc, name) == 0);
    assert!(offset_of!(StateDesc, parent_state) == 16);
    assert!(offset_of!(StateDesc, parent_variant) == 32);
    assert!(offset_of!(StateDesc, variant_count) == 36);
    assert!(offset_of!(StateDesc, default_variant) == 40);
    assert!(offset_of!(StateDesc, _pad) == 44);

    assert!(size_of::<QueryTermDesc>() == 8 && align_of::<QueryTermDesc>() == 4);
    assert!(offset_of!(QueryTermDesc, component) == 0 && offset_of!(QueryTermDesc, flags) == 4);

    assert!(size_of::<QueryDesc>() == 16 && align_of::<QueryDesc>() == 8);
    assert!(offset_of!(QueryDesc, terms) == 0);
    assert!(offset_of!(QueryDesc, term_count) == 8);
    assert!(offset_of!(QueryDesc, flags) == 12);

    assert!(size_of::<ResourceAccessDesc>() == 8 && align_of::<ResourceAccessDesc>() == 4);
    assert!(
        offset_of!(ResourceAccessDesc, handle) == 0 && offset_of!(ResourceAccessDesc, flags) == 4
    );

    assert!(size_of::<SystemDesc>() == 128 && align_of::<SystemDesc>() == 8);
    assert!(offset_of!(SystemDesc, name) == 0);
    assert!(offset_of!(SystemDesc, schedule_name) == 16);
    assert!(offset_of!(SystemDesc, set_name) == 32);
    assert!(offset_of!(SystemDesc, before_set) == 48);
    assert!(offset_of!(SystemDesc, after_set) == 64);
    assert!(offset_of!(SystemDesc, entry_fn) == 80);
    assert!(offset_of!(SystemDesc, queries) == 88);
    assert!(offset_of!(SystemDesc, resources) == 96);
    assert!(offset_of!(SystemDesc, schedule_state_handle) == 104);
    assert!(offset_of!(SystemDesc, schedule_state_variant) == 108);
    assert!(offset_of!(SystemDesc, when_state_handle) == 112);
    assert!(offset_of!(SystemDesc, when_state_variant) == 116);
    assert!(offset_of!(SystemDesc, query_count) == 120);
    assert!(offset_of!(SystemDesc, res_count) == 122);
    assert!(offset_of!(SystemDesc, flags) == 124);

    assert!(size_of::<ObserverDesc>() == 64 && align_of::<ObserverDesc>() == 8);
    assert!(offset_of!(ObserverDesc, name) == 0);
    assert!(offset_of!(ObserverDesc, event_handle) == 16);
    assert!(offset_of!(ObserverDesc, query_count) == 20);
    assert!(offset_of!(ObserverDesc, target_entity) == 24);
    assert!(offset_of!(ObserverDesc, entry_fn) == 32);
    assert!(offset_of!(ObserverDesc, queries) == 40);
    assert!(offset_of!(ObserverDesc, resources) == 48);
    assert!(offset_of!(ObserverDesc, res_count) == 56);
    assert!(offset_of!(ObserverDesc, flags) == 60);

    assert!(size_of::<ExportedFnDesc>() == 32 && align_of::<ExportedFnDesc>() == 8);
    assert!(offset_of!(ExportedFnDesc, name) == 0);
    assert!(offset_of!(ExportedFnDesc, sig_hash) == 16);
    assert!(offset_of!(ExportedFnDesc, func) == 24);

    assert!(size_of::<ModuleDesc>() == 88 && align_of::<ModuleDesc>() == 8);
    assert!(offset_of!(ModuleDesc, struct_size) == 0);
    assert!(offset_of!(ModuleDesc, abi_version) == 4);
    assert!(offset_of!(ModuleDesc, name) == 8);
    assert!(offset_of!(ModuleDesc, components) == 24);
    assert!(offset_of!(ModuleDesc, component_count) == 32);
    assert!(offset_of!(ModuleDesc, state_count) == 36);
    assert!(offset_of!(ModuleDesc, states) == 40);
    assert!(offset_of!(ModuleDesc, systems) == 48);
    assert!(offset_of!(ModuleDesc, system_count) == 56);
    assert!(offset_of!(ModuleDesc, observer_count) == 60);
    assert!(offset_of!(ModuleDesc, observers) == 64);
    assert!(offset_of!(ModuleDesc, exports) == 72);
    assert!(offset_of!(ModuleDesc, export_count) == 80);
    assert!(offset_of!(ModuleDesc, _pad) == 84);

    assert!(size_of::<KalpaHostApi>() == 112 && align_of::<KalpaHostApi>() == 8);
    assert!(offset_of!(KalpaHostApi, struct_size) == 0);
    assert!(offset_of!(KalpaHostApi, abi_version) == 4);
    assert!(offset_of!(KalpaHostApi, register_module) == 8);
    assert!(offset_of!(KalpaHostApi, resolve_handle) == 16);
    assert!(offset_of!(KalpaHostApi, for_each_chunk) == 24);
    assert!(offset_of!(KalpaHostApi, iter_next_chunk) == 32);
    assert!(offset_of!(KalpaHostApi, res_ptr) == 40);
    assert!(offset_of!(KalpaHostApi, entity_get) == 48);
    assert!(offset_of!(KalpaHostApi, cmd_flush_or_grow) == 56);
    assert!(offset_of!(KalpaHostApi, mem_alloc) == 64);
    assert!(offset_of!(KalpaHostApi, mem_realloc) == 72);
    assert!(offset_of!(KalpaHostApi, mem_dealloc) == 80);
    assert!(offset_of!(KalpaHostApi, spawn_task) == 88);
    assert!(offset_of!(KalpaHostApi, call_exported) == 96);
    assert!(offset_of!(KalpaHostApi, log_or_fault) == 104);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    struct AlignedBuf<const N: usize>([u8; N]);

    #[test]
    fn inline_str_truncates_on_char_boundary() {
        let s = InlineStr::<4>::from_str_trunc("a😀b");
        assert_eq!(s.as_str(), "a");
        assert_eq!(s.len, 1);

        let exact = InlineStr::<8>::from_str_trunc("kalpa");
        assert_eq!(exact.as_str(), "kalpa");
        assert_eq!(exact.len, 5);

        let def: InlineStr<32> = InlineStr::default();
        assert_eq!(def.as_str(), "");
    }

    #[test]
    fn cmd_writer_encodes_aligned_records_and_spawn_batch() {
        let mut backing = AlignedBuf([0u8; 512]);
        let mut writer = CmdWriter::new(&mut backing.0).expect("16B aligned");

        // 1. Spawn with temp_slot = 1 and a 5-byte component (padded to 16 B)
        let comp_data = [1u8, 2, 3, 4, 5];
        let comps = [CmdComp {
            comp: HandleId(7),
            align: 4,
            bytes: &comp_data,
        }];
        writer
            .write(KalpaCmd::Spawn {
                parent: EntityTarget::Root,
                temp_slot: 1,
                comps: &comps,
            })
            .expect("spawn fits");
        // Header (16) + Spawn prefix (16) + CompHdr (16) + pad16(5) (16) = 64
        assert_eq!(writer.cursor(), 64);

        // 2. SpawnBatch with 3 items of stride 5 (15 bytes -> padded to 16 B at block end, NOT per-item)
        let batch_bytes = [9u8; 15];
        let batch_comps = [CmdBatchComp {
            comp: HandleId(8),
            stride: 5,
            align: 1,
            bytes: &batch_bytes,
        }];
        writer
            .write(KalpaCmd::SpawnBatch {
                count: 3,
                comps: &batch_comps,
            })
            .expect("spawn_batch fits");
        // 64 + Header(16) + Prefix(16) + CompHdr(16) + pad16(15) (16) = 128
        assert_eq!(writer.cursor(), 128);

        // 3. SetState
        writer
            .write(KalpaCmd::SetState {
                state: HandleId(3),
                next_variant: 2,
                force: true,
            })
            .expect("set_state fits");
        // 128 + Header(16) + Payload(16) = 160
        assert_eq!(writer.cursor(), 160);

        // 4. AddRelation + DebugGizmo
        writer
            .write(KalpaCmd::AddRelation {
                source: EntityTarget::Temp(1),
                target: EntityTarget::Existing(EntityBits(42)),
                rel: HandleId(9),
            })
            .expect("add_relation fits");
        // 160 + Header(16) + Payload(32) = 208
        assert_eq!(writer.cursor(), 208);

        writer
            .write(KalpaCmd::DebugGizmo {
                kind: GIZMO_KIND_SPHERE,
                radius: 1.5,
                p0: [1.0, 2.0, 3.0],
                p1: [0.0; 3],
                color: [1.0, 0.0, 0.0, 1.0],
            })
            .expect("gizmo fits");
        // 208 + Header(16) + Payload(48) = 272
        assert_eq!(writer.cursor(), 272);
        assert_eq!(writer.cursor() % 16, 0);

        // Check header bytes for SpawnBatch at offset 64
        let slice = writer.written();
        assert_eq!(slice[64], CmdOpcode::SpawnBatch as u8);
        let payload_len = u32::from_le_bytes([slice[68], slice[69], slice[70], slice[71]]);
        assert_eq!(payload_len, 48);
        // CompHdr.byte_len at offset 64 + 16 + 16 + 4 = 100 must be exact 15 (3 * 5)
        let batch_byte_len = u32::from_le_bytes([slice[100], slice[101], slice[102], slice[103]]);
        assert_eq!(batch_byte_len, 15);
    }

    #[test]
    fn cmd_writer_rejects_unaligned_and_overflow_transactionally() {
        let mut unaligned = [0u8; 64];
        let offset = if (unaligned.as_ptr() as usize).is_multiple_of(16) {
            1
        } else {
            0
        };
        assert_eq!(
            CmdWriter::new(&mut unaligned[offset..]).err(),
            Some(KalpaResult::ERR_INVALID_ARG)
        );

        let mut small = AlignedBuf([0u8; 32]);
        let mut writer = CmdWriter::new(&mut small.0).expect("aligned");
        assert_eq!(
            writer.write(KalpaCmd::AddRelation {
                source: EntityTarget::Root,
                target: EntityTarget::Root,
                rel: HandleId(1),
            }),
            Err(KalpaResult::ERR_OUT_OF_MEMORY)
        );
        assert_eq!(writer.cursor(), 0);
    }
}
