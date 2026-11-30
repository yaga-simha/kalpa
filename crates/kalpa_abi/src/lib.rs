#![no_std]
//! Frozen 13-slot C99/C11 narrow-waist ABI for Kalpa (`#![no_std]`, zero external dependencies).
//!
//! # Intent
//!
//! `kalpa_abi` defines the **single** binary contract shared between the Bevy host runtime
//! (`kalpa_runtime`) and live guest modules — both in-memory Cranelift-JITted Kratu scripts
//! (`crates/kratu`) and ahead-of-time native `.cdylib` helper libraries written in C, C++, Zig,
//! or Rust. Keeping this crate `#![no_std]` with zero dependencies ensures guests compile in
//! complete isolation from `bevy` and `std`, while giving the host a small, auditable FFI surface.
//!
//! # How It Delivers
//!
//! The ABI is organized around three interlocking mechanisms:
//!
//! 1. **Frozen 13-slot vtable ([`KalpaHostApi`]):** A `112 B` struct of `Option<unsafe extern "C" fn>`
//!    pointers (`0..=12`) handed to every guest at load time.
//! 2. **Push-based cache-line chunk iteration ([`ChunkView`], [`ColView`]):** Instead of per-entity
//!    FFI calls, Slot 2 (`for_each_chunk`) pushes contiguous ECS archetype slices (`64 B` chunk header,
//!    `32 B` column descriptors) sequentially or across Bevy's `ComputeTaskPool`.
//! 3. **16-byte-aligned deferred command slabs ([`CmdBuf`], [`cmd`]):** Workers record structural
//!    world mutations into thread-local slabs replayed zero-copy inside `System::apply_deferred`.
//!
//! ```text
//!  Guest Module (Kratu JIT or .cdylib)                Bevy Host (`kalpa_runtime`)
//!  ───────────────────────────────────                ───────────────────────────
//!  1. Load / Init:
//!     ├─ Slot 0  register_module(LoadCtx, ModuleDesc) ──► Registers components, states,
//!     └─ Slot 1  resolve_handle(HostCtx, kind, name)  ◄── Returns dense 1-based HandleId
//!
//!  2. Hot System Loop (runs on Bevy ComputeTaskPool):
//!     ├─ Slot 2  for_each_chunk(SysCtx, q_idx, cb)    ◄── Pushes 64B ChunkView + 32B ColView
//!     │          cb(&ChunkView) -> dirty_mask | STOP  ──► Bumps Column::get_summary_tick()
//!     ├─ Slot 4  res_ptr(SysCtx, res_idx, is_mut)     ◄── Direct pointer to POD singleton
//!     └─ Slot 5  entity_get(SysCtx, q, entity, ...)   ◄── O(1) random lookup (+ lazy tick)
//!
//!  3. Deferred Structural Mutations (replayed in `System::apply_deferred`):
//!     └─ Slot 6  cmd_flush_or_grow(SysCtx, CmdBuf)    ──► 16B-aligned CmdBuf slabs (see `cmd`)
//!
//!  4. Isolation, Cross-Module Calls & Diagnostics:
//!     ├─ Slots 7..=9  mem_{alloc,realloc,dealloc}     ──► Per-module TalcLock ModHeap
//!     ├─ Slot 11      call_exported(SysCtx, fn_id)    ──► Zero-atomic sync helper/mod call
//!     ├─ Slot 12      log_or_fault(HostCtx, level)    ──► Tracing log or guest fault trigger
//!     └─ Slots 3, 10  iter_next_chunk / spawn_task    ──► Reserved (`ERR_UNSUPPORTED`)
//! ```
//!
//! # Constraints & Order of Operations
//!
//! 1. **13-Slot Freeze:** [`KalpaHostApi`] has **exactly 13 function-pointer slots (`0..=12`,
//!    `112 B` on 64-bit)**. Never add a 14th slot; extend behavior via [`cmd::CmdOpcode`] records,
//!    [`QUERY_KIND_MESSAGE`], or Slot 11 exported calls.
//! 2. **Zero Implicit Padding:** Every `#[repr(C)]` struct is sized and ordered so C99, C11, and
//!    Rust agree on every field offset, enforced at compile time by `assert_abi_layouts!` and in C
//!    by `KALPA_STATIC_ASSERT` inside `include/kalpa_abi.h`.
//! 3. **No Hardcoded `Transform`:** Bevy's `Transform` is `#[repr(Rust)]` and may reorder fields
//!    across builds (e.g. `-Zrandomize-layout`). Guests read field offsets dynamically from the
//!    built-in read-only [`TransformLayout`] resource via Slot 4.
//! 4. **Init Before Run:** Guests must validate `KalpaHostApi::struct_size` / `abi_version`,
//!    register their [`ModuleDesc`] via Slot 0, and cache [`HandleId`]s via Slot 1 during module
//!    initialization before any system enters Slot 2/4/5/6/11.
//! 5. **No Unwinding:** Every `extern "C"` callback or host slot is strictly `nounwind`.
//!
//! # Outcomes
//!
//! - Guest modules build with zero Bevy dependencies and zero heap allocation (for Kratu JIT).
//! - Host change-detection stays accurate with one `Column::get_summary_tick()` bump per chunk
//!   returned from [`ChunkCallbackFn`].
//! - Hot-reloading or faulting a module tears down cleanly at `ModLifecycleFlush` without dangling
//!   pointers or host crashes.
//!
//! # Examples
//!
//! Constructing core wire primitives safely in `#![no_std]` code:
//!
//! ```rust
//! use kalpa_abi::{HandleId, InlineStr, KalpaResult, StrView};
//!
//! let label = InlineStr::<32>::from_str_trunc("spinner");
//! assert_eq!(label.as_str(), "spinner");
//!
//! let view = StrView::from_static("spinner");
//! assert_eq!(view.len, 7);
//!
//! assert_eq!(HandleId::INVALID.0, 0);
//! assert_eq!(KalpaResult::OK.0, 0);
//! ```
//!
//! Conceptual guest chunk callback processing a dense `f32` column and returning its dirty mask:
//!
//! ```rust,ignore
//! use core::ffi::c_void;
//! use kalpa_abi::{ChunkView, ColView};
//!
//! unsafe extern "C" fn scale_dt(chunk: *const ChunkView, _user_data: *mut c_void) -> u64 {
//!     let c = &*chunk;
//!     let col0: &ColView = &*c.cols;
//!     for i in 0..c.len {
//!         let val = &mut *(col0.ptr.add(i * col0.stride as usize) as *mut f32);
//!         *val *= 2.0;
//!         if !col0.changed_ticks.is_null() {
//!             *col0.changed_ticks.add(i) = c.this_run_tick;
//!         }
//!     }
//!     1u64 << 0 // Mark column 0 dirty so Bevy bumps Column::get_summary_tick() once for this chunk.
//! }
//! ```

/// Compile-time ABI layout table asserting exact byte size, alignment, and field offsets.
///
/// Any struct edit that shifts a field or introduces implicit padding fails compilation immediately,
/// keeping Rust wire types byte-for-byte synchronized with `include/kalpa_abi.h` and `CONTRACTS.md`.
macro_rules! assert_abi_layouts {
    ($($ty:ty : ($size:expr, $align:expr) $([ $($field:ident = $off:expr),* $(,)? ])?),* $(,)?) => {
        const _: () = {
            $(
                assert!(core::mem::size_of::<$ty>() == $size);
                assert!(core::mem::align_of::<$ty>() == $align);
                $($(assert!(core::mem::offset_of!($ty, $field) == $off);)*)?
            )*
        };
    };
}

pub mod cmd;

pub use cmd::*;

use core::{
    ffi::c_void,
    marker::{PhantomData, PhantomPinned},
};

// ============================================================================
// 1. ABI Version, Status Codes & Opaque Host Context Pointers
// ============================================================================

/// ABI wire version (`0x0001_0000`: major `1`, minor `0`).
///
/// # Intent
/// Guards binary compatibility across independently compiled guests and hosts.
///
/// # Constraints & Order of Operations
/// Both [`KalpaHostApi::abi_version`] and [`ModuleDesc::abi_version`] must equal `ABI_VERSION`
/// before any registration or dispatch occurs; mismatches return [`KalpaResult::ERR_INVALID_ARG`]
/// or reject module loading.
pub const ABI_VERSION: u32 = 0x0001_0000;

/// Permanently frozen [`KalpaHostApi`] function-pointer slot count (`0..=12`).
///
/// New host capabilities must use [`cmd::CmdOpcode`] records, [`QUERY_KIND_MESSAGE`], or Slot 11
/// exported functions instead of expanding this table.
pub const KALPA_HOST_API_SLOT_COUNT: usize = 13;

/// High bit flagging an intra-module component index in [`ComponentDesc::required_comps`].
///
/// # Intent
/// Allows a module to declare `require(...)` dependencies on its own newly registered components
/// before global [`HandleId`]s have been assigned.
///
/// # How It Delivers
/// Guests encode `local_comp_index as u32 | LOCAL_COMP_HANDLE_BIT` in `required_comps`; during
/// Slot 0 (`register_module`), the host resolves each tagged entry to the newly allocated
/// global [`HandleId`] and wires Bevy's `RequiredComponentsRegistrator`.
pub const LOCAL_COMP_HANDLE_BIT: u32 = 1 << 31;

/// Status and error codes returned across the Kalpa C ABI (`4 B`, `#[repr(transparent)]`).
///
/// # Intent
/// Provides a `#[no_std]`, C-compatible return code enum without Rust `Result` ABI instability.
///
/// # Outcomes
/// `KalpaResult::OK` (`0`) indicates success; non-zero values indicate deterministic failure
/// reasons that allow the host or guest to recover cleanly without unwinding or panicking.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KalpaResult(pub u32);

impl KalpaResult {
    /// Operation succeeded (`0`).
    pub const OK: Self = Self(0);
    /// Invalid argument, alignment, enum discriminant, or wire payload passed across the ABI (`1`).
    pub const ERR_INVALID_ARG: Self = Self(1);
    /// Unexpected null or misaligned pointer passed across the ABI (`2`).
    pub const ERR_NULL_PTR: Self = Self(2);
    /// Requested handle, symbol, resource, query, or component was not found (`3`).
    pub const ERR_NOT_FOUND: Self = Self(3);
    /// Command buffer slab or per-module `ModHeap` capacity exhausted (`4`).
    pub const ERR_OUT_OF_MEMORY: Self = Self(4);
    /// Existing component schema hash or layout mismatch during live reload (`5`).
    pub const ERR_SCHEMA_MISMATCH: Self = Self(5);
    /// Target Bevy schedule is currently leased by an active run (`6`).
    pub const ERR_SCHEDULE_LEASED: Self = Self(6);
    /// Operation or reserved ABI slot (`3` or `10`) is unsupported in the current runtime configuration (`7`).
    pub const ERR_UNSUPPORTED: Self = Self(7);
    /// Module Ed25519 cryptographic signature verification failed (`8`).
    pub const ERR_SIGNATURE_INVALID: Self = Self(8);
    /// Guest module triggered an unrecoverable runtime fault (`9`).
    pub const ERR_FAULT: Self = Self(9);
}

/// Declares zero-sized, `!Unpin`, `!Send`, `!Sync` opaque FFI context marker structs.
///
/// Guests only ever hold raw pointers (`*mut LoadCtx`, `*const HostCtx`, etc.) handed in by the
/// host and pass them back into ABI slots — they can never construct or dereference them.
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
    LoadCtx => "Opaque host-owned module registration context (valid strictly during Slot 0 `register_module`).",
    HostCtx => "Opaque host-owned general service context (valid during Slot 1 `resolve_handle` and Slot 12 `log_or_fault`).",
    SysCtx  => "Opaque host-owned per-system / per-worker execution context (valid during Slots 2..=6 and 11; worker-local inside `for_each_chunk`).",
    ModCtx  => "Opaque host-owned per-module lifecycle & `ModHeap` context (valid during Slots 7..=10 until module unload).",
);

// ============================================================================
// 2. Core POD Wire Primitives (Zero Implicit Padding)
// ============================================================================

/// Borrowed UTF-8 string slice passed across the C ABI (`16 B`, align `8`).
///
/// # Intent
/// Mirrors `(const uint8_t *ptr, size_t len)` without requiring NUL termination or heap allocation.
///
/// # Constraints & Order of Operations
/// - When `len == 0`, `ptr` may be null or dangling; host readers normalize `(NULL, 0)` before
///   constructing `&str`.
/// - Borrowed bytes must remain valid for the duration of the FFI call.
///
/// # Examples
///
/// ```rust
/// use kalpa_abi::StrView;
///
/// let empty = StrView::EMPTY;
/// assert_eq!(empty.len, 0);
///
/// let name = StrView::from_static("Transform");
/// assert_eq!(name.len, 9);
/// ```
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StrView {
    /// Pointer to UTF-8 bytes (may be null only when `len == 0`).
    pub ptr: *const u8,
    /// Byte length of the string (not NUL-terminated).
    pub len: usize,
}

impl StrView {
    /// Empty string view using a non-null dangling pointer (`len == 0`).
    pub const EMPTY: Self = Self {
        ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(),
        len: 0,
    };

    /// Creates a [`StrView`] borrowing a `'static` Rust string literal.
    pub const fn from_static(s: &'static str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    /// Creates a [`StrView`] from a raw pointer and byte length.
    ///
    /// If `len > 0`, `ptr` must point to `len` readable UTF-8 bytes for the duration of the call
    /// that consumes this view.
    pub const fn from_raw(ptr: *const u8, len: usize) -> Self {
        Self { ptr, len }
    }
}

impl Default for StrView {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Fixed-capacity POD UTF-8 string stored inline inside ECS components (`4 + N` bytes, align `4`).
///
/// # Intent
/// Replaces heap-allocated `String` inside ECS components (`EntityName`, `SurfaceAssets`,
/// `MeshSource`) so components remain `Copy`, destructor-free, and safe to store in `CmdBuf` slabs.
///
/// # Layout Invariant
/// `N` **must** be a multiple of `4` (e.g. `32`, `64`, `128`) so `size_of::<InlineStr<N>>() == 4 + N`
/// with zero trailing padding.
///
/// # Outcomes
/// - [`InlineStr::from_str_trunc`] truncates cleanly at a UTF-8 code-point boundary.
/// - [`InlineStr::as_str`] clamps out-of-bounds `len` and invalid UTF-8 defensively without panicking.
///
/// # Examples
///
/// ```rust
/// use kalpa_abi::InlineStr;
///
/// let s = InlineStr::<32>::from_str_trunc("kalpa_cube");
/// assert_eq!(s.as_str(), "kalpa_cube");
/// assert_eq!(s.len, 10);
/// ```
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct InlineStr<const N: usize> {
    /// Active byte length (`<= N`).
    pub len: u32,
    /// UTF-8 byte buffer (zero-filled beyond `len`).
    pub bytes: [u8; N],
}

impl<const N: usize> InlineStr<N> {
    /// Creates an empty, zero-filled [`InlineStr`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            len: 0,
            bytes: [0u8; N],
        }
    }

    /// Creates an [`InlineStr`] from `s`, truncating cleanly on a UTF-8 char boundary if `s.len() > N`.
    #[inline]
    pub fn from_str_trunc(s: &str) -> Self {
        let end = if s.len() <= N {
            s.len()
        } else {
            // Walk back from `N` so multi-byte UTF-8 code points are never split.
            let mut e = N;
            while e > 0 && !s.is_char_boundary(e) {
                e -= 1;
            }
            e
        };
        let mut bytes = core::mem::MaybeUninit::<[u8; N]>::uninit();
        let dst = bytes.as_mut_ptr().cast::<u8>();
        // SAFETY: `end <= N` and `end <= s.len()`, `dst` is writable for `N` bytes and disjoint
        // from `s`; we initialize `[0..end]` via copy and `[end..N]` via zero-fill so all `N`
        // bytes are initialized before `assume_init()`.
        let bytes = unsafe {
            if end > 0 {
                core::ptr::copy_nonoverlapping(s.as_ptr(), dst, end);
            }
            if end < N {
                core::ptr::write_bytes(dst.add(end), 0, N - end);
            }
            bytes.assume_init()
        };
        Self {
            len: end as u32,
            bytes,
        }
    }

    /// Returns the valid UTF-8 prefix currently stored in this buffer (never panics).
    #[inline]
    pub fn as_str(&self) -> &str {
        // Untrusted guest POD bytes may write `len > N` or invalid UTF-8; clamp defensively.
        let slice = &self.bytes[..(self.len as usize).min(N)];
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

/// 1-based dense host handle identifying a component, resource, event, message, relation, state,
/// or exported function (`4 B`, `0` = [`HandleId::INVALID`]).
///
/// Resolved once at module initialization via Slot 1 (`resolve_handle`) and passed by value in hot
/// descriptors and `CmdBuf` commands.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct HandleId(pub u32);

impl HandleId {
    /// Invalid / unassigned handle sentinel (`0`).
    pub const INVALID: Self = Self(0);
}

/// Exact Bevy `Entity::to_bits()` wire representation (`8 B`, `0` = [`EntityBits::INVALID`]).
///
/// # Constraints
/// Host replay **must** decode this via `Entity::try_from_bits(bits.0)` (never `Entity::from_bits`,
/// which panics on `0` or corrupt generation bits).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct EntityBits(pub u64);

impl EntityBits {
    /// Invalid / null entity sentinel (`0`).
    pub const INVALID: Self = Self(0);
}

/// Runtime layout descriptor for host-native `#[repr(Rust)]` `bevy::transform::components::Transform`
/// (`24 B`, align `4`, zero padding).
///
/// # Intent
/// Enables zero-copy access to Bevy's native `Transform` component from Cranelift JIT and C/C++/Zig
/// helper DLLs without mirroring `Transform` as a `#[repr(C)]` struct.
///
/// # How It Delivers
/// Because Bevy's `Transform` is `#[repr(Rust)]`, rustc reorders `Quat` (align `16`) ahead of
/// `Vec3` and `-Zrandomize-layout` can permute fields between builds. The host measures
/// `offset_of!` at startup and publishes this struct as a read-only Slot 4 resource (`"TransformLayout"`).
///
/// # Constraints & Order of Operations
/// Guests must resolve `"TransformLayout"` via Slot 1 (`RESOLVE_KIND_RES`), declare it read-only
/// in `SystemDesc::resources`, fetch it via Slot 4 (`res_ptr(..., is_mut = 0)`), and index into
/// `Transform` columns using `size` and `{translation,rotation,scale}_offset`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformLayout {
    /// `size_of::<Transform>()` in bytes (typically `48`).
    pub size: u32,
    /// `align_of::<Transform>()` in bytes (typically `16`).
    pub align: u32,
    /// Byte offset of `Transform::translation` (`Vec3`, `[f32; 3]`).
    pub translation_offset: u32,
    /// Byte offset of `Transform::rotation` (`Quat`, `[f32; 4]` xyzw).
    pub rotation_offset: u32,
    /// Byte offset of `Transform::scale` (`Vec3`, `[f32; 3]`).
    pub scale_offset: u32,
    /// Explicit zero padding so total size is `24 B`.
    pub _pad: u32,
}

// ============================================================================
// 3. Query, Column, Execution, Registration & Log Bitflags
// ============================================================================

/// Query column read access ([`ColView::flags`], [`QueryTermDesc::flags`], [`ResourceAccessDesc::flags`]).
pub const COL_FLAG_READ: u32 = 1 << 0;
/// Query column write access ([`ColView::flags`], [`QueryTermDesc::flags`], [`ResourceAccessDesc::flags`]).
pub const COL_FLAG_WRITE: u32 = 1 << 1;
/// Query column untracked access (suppresses automatic change-tick writes).
pub const COL_FLAG_UNTRACKED: u32 = 1 << 2;
/// Query column backed by sparse-set storage (`ColView::ptr` points to a `*const *mut u8` gather array).
pub const COL_FLAG_SPARSE: u32 = 1 << 3;
/// Optional query column (`ColView::ptr` is null when absent on the matched archetype).
pub const COL_FLAG_OPTIONAL: u32 = 1 << 4;

/// Query term `With<T>` archetype inclusion filter (no column data fetched).
pub const TERM_FILTER_WITH: u32 = 1 << 8;
/// Query term `Without<T>` archetype exclusion filter.
pub const TERM_FILTER_WITHOUT: u32 = 1 << 9;
/// Query term `Changed<T>` change-detection filter (`ColView::changed_ticks` populated).
pub const TERM_FILTER_CHANGED: u32 = 1 << 10;
/// Query term `Added<T>` addition-detection filter (`ColView::added_ticks` populated).
pub const TERM_FILTER_ADDED: u32 = 1 << 11;

/// Standard ECS archetype/sparse query ([`QueryDesc::flags`]).
pub const QUERY_KIND_ECS: u32 = 0;
/// Contiguous double-buffered message queue query ([`QueryDesc::flags`]; `terms[0]` is message [`HandleId`]).
pub const QUERY_KIND_MESSAGE: u32 = 1 << 0;
/// Target-side relationship traversal query ([`QueryDesc::flags`]; `terms[0]` is relation [`HandleId`],
/// `user_data` points to [`RelationTargetQueryEnv`]).
pub const QUERY_KIND_RELATION_TARGET: u32 = 1 << 1;

/// User-data envelope passed into Slot 2 (`for_each_chunk`) for [`QUERY_KIND_RELATION_TARGET`] (`16 B`, align `8`).
///
/// Packs the target entity whose incoming edges (`Children` or `RelationEdges`) are streamed,
/// alongside the guest's inner `user_data` pointer.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RelationTargetQueryEnv {
    /// Target entity whose incoming relationship sources are iterated.
    pub target_entity: EntityBits,
    /// Inner guest callback `user_data` pointer forwarded to [`ChunkCallbackFn`].
    pub inner_user_data: *mut c_void,
    /// Explicit zero padding on 32-bit targets (`16 B`, align `8`).
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
}

/// Sequential chunk push on the calling thread in deterministic archetype order (Slot 2 `for_each_chunk`).
pub const FOR_EACH_SEQ: u32 = 0;
/// Parallel chunk push across the host Bevy `ComputeTaskPool` (Slot 2 `for_each_chunk`).
pub const FOR_EACH_PAR: u32 = 1 << 0;
/// Early-exit bit (`1 << 63`) returned by [`ChunkCallbackFn`].
///
/// Bits `0..=62` simultaneously carry the chunk's dirty column bitmask so early exits (e.g. `.any()`)
/// never lose change-detection ticks for rows already modified in that chunk.
pub const CHUNK_STOP: u64 = 1 << 63;

/// Dense table-stored component ([`ComponentDesc::flags`]).
pub const COMP_FLAG_DENSE: u32 = 0;
/// Sparse-set component ([`ComponentDesc::flags`]).
pub const COMP_FLAG_SPARSE: u32 = 1 << 0;
/// Singleton POD resource ([`ComponentDesc::flags`]).
pub const COMP_FLAG_RESOURCE: u32 = 1 << 1;
/// Global observer event ([`ComponentDesc::flags`]).
pub const COMP_FLAG_GLOBAL_EVENT: u32 = 1 << 2;
/// Double-buffered message type ([`ComponentDesc::flags`]).
pub const COMP_FLAG_MESSAGE: u32 = 1 << 3;
/// Directed entity relation edge ([`ComponentDesc::flags`]).
pub const COMP_FLAG_RELATION: u32 = 1 << 4;
/// Dynamic state machine declaration ([`ComponentDesc::flags`]).
pub const COMP_FLAG_STATE: u32 = 1 << 5;
/// Entity-targeted observer event ([`ComponentDesc::flags`]).
pub const COMP_FLAG_ENTITY_EVENT: u32 = 1 << 6;
/// Non-POD opaque host resource (`drop != None`, zero `default_bytes`) borrowed exclusively via
/// Slot 4 `res_ptr` and passed as an opaque pointer to `extern fn` leaves ([`ComponentDesc::flags`]).
///
/// Note: Bits `0..=6` are already occupied (`SPARSE=1<<0`, `RESOURCE=1<<1`, `GLOBAL_EVENT=1<<2`,
/// `MESSAGE=1<<3`, `RELATION=1<<4`, `STATE=1<<5`, `ENTITY_EVENT=1<<6`), so `OPAQUE_RES` uses `1<<7`.
pub const COMP_FLAG_OPAQUE_RES: u32 = 1 << 7;

/// Resolve a component handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_COMP: u32 = 0;
/// Resolve a singleton resource handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_RES: u32 = 1;
/// Resolve an observer event handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_EVENT: u32 = 2;
/// Resolve a message queue handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_MSG: u32 = 3;
/// Resolve a relation handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_REL: u32 = 4;
/// Resolve a dynamic state machine handle (Slot 1 `resolve_handle`).
pub const RESOLVE_KIND_STATE: u32 = 5;
/// Resolve an exported cross-module function handle (Slot 1 `resolve_handle`).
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
/// Guest fault signal that disarms the offending module cleanly (Slot 12 `log_or_fault`).
pub const LOG_LEVEL_FAULT: u32 = 0xFF;

/// [`FieldDesc::type_tag`]: `bool` (`1 B`, `0` or `1`).
pub const FIELD_TYPE_BOOL: u32 = 0;
/// [`FieldDesc::type_tag`]: `u8`.
pub const FIELD_TYPE_U8: u32 = 1;
/// [`FieldDesc::type_tag`]: `i8`.
pub const FIELD_TYPE_I8: u32 = 2;
/// [`FieldDesc::type_tag`]: `u16`.
pub const FIELD_TYPE_U16: u32 = 3;
/// [`FieldDesc::type_tag`]: `i16`.
pub const FIELD_TYPE_I16: u32 = 4;
/// [`FieldDesc::type_tag`]: `u32`.
pub const FIELD_TYPE_U32: u32 = 5;
/// [`FieldDesc::type_tag`]: `i32`.
pub const FIELD_TYPE_I32: u32 = 6;
/// [`FieldDesc::type_tag`]: `u64`.
pub const FIELD_TYPE_U64: u32 = 7;
/// [`FieldDesc::type_tag`]: `i64`.
pub const FIELD_TYPE_I64: u32 = 8;
/// [`FieldDesc::type_tag`]: `f32`.
pub const FIELD_TYPE_F32: u32 = 9;
/// [`FieldDesc::type_tag`]: `f64`.
pub const FIELD_TYPE_F64: u32 = 10;
/// [`FieldDesc::type_tag`]: `vec2` (`[f32; 2]`).
pub const FIELD_TYPE_VEC2: u32 = 11;
/// [`FieldDesc::type_tag`]: `vec3` (`[f32; 3]`).
pub const FIELD_TYPE_VEC3: u32 = 12;
/// [`FieldDesc::type_tag`]: `vec4` (`[f32; 4]`).
pub const FIELD_TYPE_VEC4: u32 = 13;
/// [`FieldDesc::type_tag`]: `quat` (`[f32; 4]` xyzw).
pub const FIELD_TYPE_QUAT: u32 = 14;
/// [`FieldDesc::type_tag`]: `mat4` (`[f32; 16]` column-major).
pub const FIELD_TYPE_MAT4: u32 = 15;
/// [`FieldDesc::type_tag`]: [`EntityBits`] (`u64`).
pub const FIELD_TYPE_ENTITY: u32 = 16;
/// [`FieldDesc::type_tag`]: [`InlineStr`] (`u32 len + [u8; N]`).
pub const FIELD_TYPE_INLINE_STR: u32 = 17;
/// [`FieldDesc::type_tag`]: fixed-length POD array `[T; N]`.
pub const FIELD_TYPE_ARRAY: u32 = 18;
/// [`FieldDesc::type_tag`]: nested POD struct.
pub const FIELD_TYPE_STRUCT: u32 = 19;
/// [`FieldDesc::type_tag`]: POD tagged enum.
pub const FIELD_TYPE_ENUM: u32 = 20;
/// [`FieldDesc::type_tag`]: POD `Option<T>` (`tag + payload`).
pub const FIELD_TYPE_OPTION: u32 = 21;

/// Hint that the system may dispatch queries using [`FOR_EACH_PAR`] ([`SystemDesc::flags`]).
pub const SYS_FLAG_PARALLEL: u32 = 1 << 0;
/// Queue a one-shot system on the permanent `OncePost` anchor (after `KalpaDynamicSet`; default for `once`).
pub const SYS_FLAG_ONCE_POST: u32 = 1 << 1;
/// Queue a one-shot system on the permanent `OncePre` anchor (before `KalpaDynamicSet`).
pub const SYS_FLAG_ONCE_PRE: u32 = 1 << 2;

/// Per-entity observer template flag ([`ObserverDesc::flags`]).
///
/// Template observers stay inactive until bound to an entity via `CmdOpcode::Observe`.
pub const OBS_FLAG_TEMPLATE: u32 = 1 << 0;
/// Lifecycle observer triggered on Bevy `Add<C>` ([`ObserverDesc::event_handle`] = component handle).
pub const OBS_FLAG_ON_ADD: u32 = 1 << 1;
/// Lifecycle observer triggered on Bevy `Remove<C>` ([`ObserverDesc::event_handle`] = component handle).
pub const OBS_FLAG_ON_REMOVE: u32 = 1 << 2;
/// Observer context flag written into [`SysCtxHeader::obs_flags`] by `stop_propagation();` to halt
/// further `EntityEvent` bubbling (`8 B` header at offset `0` of host `SysCtx`).
pub const OBS_CTX_STOP_PROPAGATE: u32 = 1 << 0;

/// Fixed 8-byte header placed at offset `0` of every host `SysCtx` (`8 B`, align `4`, zero padding).
///
/// Guests running inside [`ObserverEntryFn`] may atomically/directly OR [`OBS_CTX_STOP_PROPAGATE`]
/// into `obs_flags` (`*(sys_ctx as *mut u32) |= OBS_CTX_STOP_PROPAGATE`) without an FFI call.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SysCtxHeader {
    /// Observer control flags (`OBS_CTX_STOP_PROPAGATE`).
    pub obs_flags: u32,
    /// Explicit zero padding (`8 B`).
    pub _pad: u32,
}

// ============================================================================
// 4. Hot-Path Chunk & Command Buffer Views (Cache-Line Aligned)
// ============================================================================

/// Single query column view inside a [`ChunkView`] (`32 B` = half cache line, align `8`).
///
/// # Intent
/// Exposes one ECS component column (or message slice) to guest callbacks without per-row FFI calls.
///
/// # How It Delivers
/// - **Dense table columns (`flags & COL_FLAG_SPARSE == 0`):** Element `i` resides contiguously at
///   `ptr.add(i * stride as usize)`.
/// - **Sparse-set columns (`flags & COL_FLAG_SPARSE != 0`):** `ptr` points to a host-owned
///   reusable gather table of `*mut u8`, so element `i` is `*(ptr as *const *mut u8).add(i)`.
/// - **Optional columns (`flags & COL_FLAG_OPTIONAL != 0`):** `ptr` is null when the current
///   archetype lacks this component.
///
/// # Constraints
/// Guests reading `changed_ticks` or `added_ticks` must check for null first (`added_ticks` is
/// populated only for [`TERM_FILTER_ADDED`]; `changed_ticks` only for [`COL_FLAG_WRITE`] or
/// [`TERM_FILTER_CHANGED`]).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ColView {
    /// Dense base pointer, or `*const *mut u8` gather table when [`COL_FLAG_SPARSE`] is set; null if absent [`COL_FLAG_OPTIONAL`].
    pub ptr: *mut u8,
    /// Per-row Bevy added-tick array (null unless [`TERM_FILTER_ADDED`] was declared).
    pub added_ticks: *const u32,
    /// Per-row Bevy changed-tick array (null unless [`COL_FLAG_WRITE`] or [`TERM_FILTER_CHANGED`]).
    pub changed_ticks: *mut u32,
    /// Byte stride between adjacent dense elements (`size_of::<T>()`).
    pub stride: u32,
    /// Bitwise OR of `COL_FLAG_*` and `TERM_FILTER_*`.
    pub flags: u32,
}

/// 16-byte-aligned host-arena command buffer slab (`24 B`, align `8`).
///
/// # Intent
/// Buffers deferred structural world mutations (`Spawn`, `Insert`, `Despawn`, `SendMsg`, etc.)
/// produced during parallel or sequential query callbacks without mutating the Bevy `World` mid-query.
///
/// # Constraints & Order of Operations
/// Guests encode records via [`CmdWriter`] (or inline Cranelift stores) and invoke Slot 6
/// (`cmd_flush_or_grow`) whenever `cap - cursor < needed_bytes`. The host replays every slab in
/// deterministic order inside `System::apply_deferred`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdBuf {
    /// 16-byte-aligned host-arena slab base pointer.
    pub ptr: *mut u8,
    /// Current byte offset written (always a multiple of `16` between records).
    pub cursor: usize,
    /// Total slab capacity in bytes.
    pub cap: usize,
}

/// Cache-line-sized query chunk pushed to [`ChunkCallbackFn`] (`64 B` = 1 cache line, align `8`).
///
/// # Intent
/// Packs every pointer, tick, and command slab a guest callback needs to process a contiguous
/// Bevy archetype table slice (or message queue slice when `flags & QUERY_KIND_MESSAGE != 0`)
/// inside a single cache line.
///
/// # Constraints & Order of Operations
/// - `col_count` is capped at `63` because bit `63` of [`ChunkCallbackFn`]'s return value is
///   reserved for [`CHUNK_STOP`].
/// - `sys_ctx` is a thread-safe worker context valid for nested Slot 4/5/6/11/12 calls on the
///   current callback thread; never stash it beyond the callback return.
///
/// # Outcomes
/// When [`ChunkCallbackFn`] writes `this_run_tick` into modified rows' `changed_ticks[i]` and
/// sets bit `k` in the returned `u64` mask, the host bumps Bevy's `Column::get_summary_tick()`
/// once for the entire chunk instead of per entity.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ChunkView {
    /// Thread-safe per-worker [`SysCtx`] valid for nested Slot 4/5/6/11/12 calls on this thread.
    pub sys_ctx: *mut SysCtx,
    /// Contiguous `Table::entities()` slice of length `len` (null for [`QUERY_KIND_MESSAGE`]).
    pub entities: *const EntityBits,
    /// Array of `col_count` [`ColView`] descriptors (`col_count <= 63`).
    pub cols: *const ColView,
    /// Worker-local 16-byte-aligned [`CmdBuf`] slab for deferred commands.
    pub cmd_buf: *mut CmdBuf,
    /// Number of rows (entities or messages) in this chunk.
    pub len: usize,
    /// Number of columns in `cols` (max `63`, because bit `63` of the return mask is [`CHUNK_STOP`]).
    pub col_count: u32,
    /// Bevy system `last_run` tick (`Tick::get()`) for evaluating `Changed`/`Added` filters.
    pub last_run_tick: u32,
    /// Bevy system `this_run` tick (`Tick::get()`) written into `changed_ticks[i]` on mutation.
    pub this_run_tick: u32,
    /// Chunk metadata flags (e.g. [`QUERY_KIND_MESSAGE`]).
    pub flags: u32,
    /// Explicit zero padding on 32-bit targets so `dirty_col_mask` is 8-byte aligned (`48 B`).
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
    /// Reserved for pull-path dirty masks (Slot 2 push returns the dirty mask directly as `u64`).
    pub dirty_col_mask: u64,
}

// ============================================================================
// 5. Guest Callback Signatures (All Strictly `nounwind`)
// ============================================================================

/// Callback invoked by the host for each chunk during Slot 2 (`for_each_chunk`).
///
/// # Intent & Outcomes
/// Delivers one [`ChunkView`] batch to the guest and collects a `u64` dirty-column summary mask
/// (bits `0..=62`), optionally OR'd with [`CHUNK_STOP`] (bit `63`) to halt iteration early (for
/// example in `.any()`) without losing dirty bits for rows already modified in this chunk.
///
/// # Safety
/// - `chunk` MUST point to a valid, host-initialized [`ChunkView`] for the duration of the call.
/// - `user_data` MUST satisfy the contract established by the caller of `for_each_chunk`.
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type ChunkCallbackFn =
    unsafe extern "C" fn(chunk: *const ChunkView, user_data: *mut c_void) -> u64;

/// Background task callback reserved for Slot 10 (`spawn_task`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned [`ModCtx`] for the task's lifetime.
/// - `args_ptr` MUST be valid for `args_len` readable bytes (or null when `args_len == 0`).
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type TaskFn = unsafe extern "C" fn(mod_ctx: *mut ModCtx, args_ptr: *const u8, args_len: usize);

/// Entry point invoked by the Bevy scheduler for each registered dynamic system.
///
/// Inside this callback, guests dispatch queries via Slot 2 (`for_each_chunk`), read/write
/// declared resources via Slot 4 (`res_ptr`), and inspect individual entities via Slot 5 (`entity_get`).
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`] scoped to this system execution.
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type SystemEntryFn = unsafe extern "C" fn(sys_ctx: *mut SysCtx);

/// Entry point invoked synchronously on immediate `Event`, `EntityEvent`, `Add<C>`, or `Remove<C>` triggers.
///
/// Commands recorded during an observer execution are flushed inside a bounded re-entrant replay
/// loop (`MAX_OBSERVER_DEPTH = 16`).
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`].
/// - `event_ptr` MUST be valid for `event_len` readable bytes (or null when `event_len == 0`).
/// - Implementation MUST NOT unwind across the C ABI boundary.
pub type ObserverEntryFn = unsafe extern "C" fn(
    sys_ctx: *mut SysCtx,
    target: EntityBits,
    event_ptr: *const u8,
    event_len: usize,
);

/// Exported cross-module or helper DLL function invoked via Slot 11 (`call_exported`).
///
/// # Intent
/// Enables zero-atomic synchronous calls into native math/physics helper DLLs or sibling modules
/// without polluting the frozen 13-slot ABI.
///
/// # Safety
/// - `sys_ctx` MUST point to a valid host-owned [`SysCtx`].
/// - `args_ptr` MUST be valid for `args_len` readable bytes (or null when `args_len == 0`).
/// - `ret_ptr` MUST be valid for `ret_cap` writable bytes (or null when `ret_cap == 0`).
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

// ============================================================================
// 6. Declarative Module Registration Descriptors (Slot 0)
// ============================================================================

/// POD struct/component field metadata used for schema hashing and live resource migration (`40 B`, align `8`).
///
/// # Intent
/// Describes a single field's name, canonical recursive type fingerprint, tag, and byte layout so
/// `kalpa_runtime` can perform field-wise live migration on reloaded `resource` singletons.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FieldDesc {
    /// Field identifier (UTF-8).
    pub name: StrView,
    /// FNV-1a 64-bit hash of the canonical recursive type (e.g. `"[vec4;8]"`, `"Option<Entity>"`).
    pub type_hash: u64,
    /// Field kind tag (`FIELD_TYPE_*`, `0..=21`).
    pub type_tag: u32,
    /// Byte offset of this field within the parent POD struct.
    pub offset: u32,
    /// Byte size of this field.
    pub size: u32,
    /// Required alignment of this field in bytes.
    pub align: u32,
}

/// Component, resource, event, message, or relation schema descriptor (`64 B` = 1 cache line, align `8`).
///
/// # Constraints
/// - Changing a `resource`'s `schema_hash` on hot-reload triggers field-wise POD migration from
///   `default_bytes` + matching `(name, type_hash, size)` fields.
/// - Changing an existing `component`'s layout on hot-reload returns [`KalpaResult::ERR_SCHEMA_MISMATCH`]
///   to avoid destructive multi-archetype migration and `Add`/`Remove` observer churn.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ComponentDesc {
    /// Canonical type name (e.g. `"sandbox::cube::CubeMotion"`).
    pub name: StrView,
    /// Structural schema fingerprint across name, size, align, and fields.
    pub schema_hash: u64,
    /// Pointer to `field_count` [`FieldDesc`] entries (used for field-wise resource migration on reload).
    pub fields: *const FieldDesc,
    /// Optional default byte image (`size` bytes, or null for zero-init / zero-sized tag).
    pub default_bytes: *const u8,
    /// Pointer to `required_count` required component handles (local indices set [`LOCAL_COMP_HANDLE_BIT`]).
    pub required_comps: *const HandleId,
    /// Exact byte size (`0` for marker tags).
    pub size: u32,
    /// Alignment in bytes (power of two, `>= 1`).
    pub align: u32,
    /// Bitwise OR of `COMP_FLAG_*`.
    pub flags: u32,
    /// Number of entries in `fields`.
    pub field_count: u16,
    /// Number of entries in `required_comps`.
    pub required_count: u16,
    /// Explicit zero padding on 32-bit targets (`48 B`, align `8`).
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
}

/// Dynamic state or substate machine descriptor (`48 B`, align `8`).
///
/// # How It Delivers
/// Registered inside `DynamicStates` so Kratu scripts and DLLs can declare runtime `States` /
/// `SubStates` enums without compile-time Rust monomorphization.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StateDesc {
    /// State enum name.
    pub name: StrView,
    /// Parent state name for substates, or empty [`StrView`] for root states.
    pub parent_state: StrView,
    /// Parent variant discriminant under which this substate is active.
    pub parent_variant: u32,
    /// Total number of enum variants (`0..variant_count`).
    pub variant_count: u32,
    /// Initial active variant discriminant.
    pub default_variant: u32,
    /// Explicit zero padding (`48 B`).
    pub _pad: u32,
}

/// Single component or filter term inside a [`QueryDesc`] (`8 B`, align `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryTermDesc {
    /// Target component or message [`HandleId`].
    pub component: HandleId,
    /// Bitwise OR of `COL_FLAG_*` and `TERM_FILTER_*`.
    pub flags: u32,
}

/// Declarative query specification registered ahead of time for Bevy `FilteredAccessSet` soundness (`16 B`, align `8`).
///
/// # Constraints
/// Every ECS or message query executed via Slot 2 (`for_each_chunk`) or Slot 5 (`entity_get`)
/// must be declared upfront in [`SystemDesc::queries`] or [`ObserverDesc::queries`] so Bevy's
/// parallel scheduler can prove disjoint access across systems.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryDesc {
    /// Pointer to `term_count` [`QueryTermDesc`] entries.
    pub terms: *const QueryTermDesc,
    /// Number of terms in `terms`.
    pub term_count: u32,
    /// [`QUERY_KIND_ECS`] or [`QUERY_KIND_MESSAGE`].
    pub flags: u32,
}

/// Resource read/write access declaration for `FilteredAccessSet` and Slot 4 `res_idx` mapping (`8 B`, align `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ResourceAccessDesc {
    /// Target resource [`HandleId`].
    pub handle: HandleId,
    /// [`COL_FLAG_READ`] or [`COL_FLAG_WRITE`].
    pub flags: u32,
}

/// Dynamic system registration descriptor (`128 B` = 2 cache lines, align `8`).
///
/// # Constraints & Order of Operations
/// - `schedule_name` must name a supported Bevy schedule (`"Startup"`, `"PreUpdate"`, `"Update"`,
///   `"FixedUpdate"`, `"PostUpdate"`, `"Last"`, `"OnEnter"`, or `"OnExit"`).
/// - On live reload, if a module's system names, schedules, and `FilteredAccessSet`s are
///   unchanged, the host swaps `entry_fn` pointers in-place at `ModLifecycleFlush` with zero
///   Bevy `Schedule` rebuild.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SystemDesc {
    /// System name (used for fast-path in-place `SystemEntryFn` hot-swap matching).
    pub name: StrView,
    /// Target schedule (`"Startup"`, `"PreUpdate"`, `"Update"`, `"FixedUpdate"`, `"PostUpdate"`, `"Last"`, `"OnEnter"`, or `"OnExit"`).
    pub schedule_name: StrView,
    /// Optional enclosing system set name (empty if none).
    pub set_name: StrView,
    /// Optional ordering constraint: run before this set (empty if none).
    pub before_set: StrView,
    /// Optional ordering constraint: run after this set (empty if none).
    pub after_set: StrView,
    /// System entry callback invoked by the Bevy scheduler.
    pub entry_fn: Option<SystemEntryFn>,
    /// Pointer to `query_count` [`QueryDesc`] entries (indexed by Slot 2 `query_idx`).
    pub queries: *const QueryDesc,
    /// Pointer to `res_count` [`ResourceAccessDesc`] entries (indexed by Slot 4 `res_idx`).
    pub resources: *const ResourceAccessDesc,
    /// Target state handle when `schedule_name` is `"OnEnter"` or `"OnExit"`.
    pub schedule_state_handle: HandleId,
    /// Target state variant discriminant for `"OnEnter"` / `"OnExit"`.
    pub schedule_state_variant: u32,
    /// Optional `run_if(in_state)` state handle (`HandleId::INVALID` if unconditional).
    pub when_state_handle: HandleId,
    /// Required variant discriminant when `when_state_handle` is non-zero.
    pub when_state_variant: u32,
    /// Number of entries in `queries`.
    pub query_count: u16,
    /// Number of entries in `resources`.
    pub res_count: u16,
    /// Bitwise OR of `SYS_FLAG_*`.
    pub flags: u32,
}

/// Dynamic observer registration descriptor (`64 B` = 1 cache line, align `8`).
///
/// # How It Delivers
/// Supports global event observers (`target_entity == INVALID`), static entity-targeted observers,
/// dynamic per-entity observers attached via `CmdOpcode::Observe`, and `Add<C>` / `Remove<C>`
/// lifecycle hooks (`OBS_FLAG_ON_ADD` / `OBS_FLAG_ON_REMOVE`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ObserverDesc {
    /// Observer name.
    pub name: StrView,
    /// Event handle (or component handle for [`OBS_FLAG_ON_ADD`] / [`OBS_FLAG_ON_REMOVE`]).
    pub event_handle: HandleId,
    /// Number of entries in `queries`.
    pub query_count: u32,
    /// Target entity (`EntityBits::INVALID` = global observer; non-zero = entity-targeted).
    pub target_entity: EntityBits,
    /// Observer entry callback invoked synchronously on trigger.
    pub entry_fn: Option<ObserverEntryFn>,
    /// Pointer to `query_count` [`QueryDesc`] entries.
    pub queries: *const QueryDesc,
    /// Pointer to `res_count` [`ResourceAccessDesc`] entries.
    pub resources: *const ResourceAccessDesc,
    /// Number of entries in `resources`.
    pub res_count: u32,
    /// Bitwise OR of `OBS_FLAG_*`.
    pub flags: u32,
    /// Explicit zero padding on 32-bit targets (`48 B`, align `8`).
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
}

/// Exported cross-module callable function descriptor (`32 B` on 64-bit, `24 B` on 32-bit, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ExportedFnDesc {
    /// Canonical exported symbol name.
    pub name: StrView,
    /// Calling signature hash validated during Slot 1 `resolve_handle`.
    pub sig_hash: u64,
    /// Synchronous entry callback invoked by Slot 11 `call_exported`.
    pub func: Option<ExportedEntryFn>,
    /// Explicit zero padding on 32-bit targets (`24 B`, align `8`).
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
}

/// Top-level declarative module manifest passed to Slot 0 (`register_module`) (`88 B`, align `8`).
///
/// # Constraints & Order of Operations
/// Guests pass this once during module init via Slot 0 with `struct_size == size_of::<ModuleDesc>()`
/// and `abi_version == ABI_VERSION`. All referenced descriptor arrays and strings are copied or
/// validated by the host before Slot 0 returns.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ModuleDesc {
    /// Must equal `size_of::<ModuleDesc>()` (`88`).
    pub struct_size: u32,
    /// Must equal [`ABI_VERSION`].
    pub abi_version: u32,
    /// Canonical module name (used to match live reloads and persist message cursors).
    pub name: StrView,
    /// Pointer to `component_count` [`ComponentDesc`] entries.
    pub components: *const ComponentDesc,
    /// Number of entries in `components`.
    pub component_count: u32,
    /// Number of entries in `states`.
    pub state_count: u32,
    /// Pointer to `state_count` [`StateDesc`] entries.
    pub states: *const StateDesc,
    /// Pointer to `system_count` [`SystemDesc`] entries.
    pub systems: *const SystemDesc,
    /// Number of entries in `systems`.
    pub system_count: u32,
    /// Number of entries in `observers`.
    pub observer_count: u32,
    /// Pointer to `observer_count` [`ObserverDesc`] entries.
    pub observers: *const ObserverDesc,
    /// Pointer to `export_count` [`ExportedFnDesc`] entries.
    pub exports: *const ExportedFnDesc,
    /// Number of entries in `exports`.
    pub export_count: u32,
    /// Explicit zero padding on 64-bit targets (`88 B`; `56 B` on 32-bit without padding).
    #[cfg(target_pointer_width = "64")]
    pub _pad: u32,
}

// ============================================================================
// 7. Frozen 13-Slot Host API Table (0..=12, 112 B)
// ============================================================================

/// Permanently frozen 13-slot host function table (`0..=12`, `112 B` on 64-bit, align `8`).
///
/// # Intent
/// Constitutes the complete runtime host interface exposed to both Kratu JIT code and native
/// `.cdylib` helper DLLs.
///
/// # Constraints
/// - Handed to guest modules at load time; callers must verify `struct_size` (`112` on 64-bit)
///   and `abi_version` (`ABI_VERSION`) before invoking any slot.
/// - Every slot is `Option<unsafe extern "C" fn(...)>` so null function pointers cannot cause
///   immediate UB in Rust and every callback strictly obeys `nounwind`.
/// - Slot count (`13`) is permanently frozen; slots `3` and `10` are reserved and return
///   [`KalpaResult::ERR_UNSUPPORTED`].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct KalpaHostApi {
    /// Must equal `size_of::<KalpaHostApi>()` (`112` on 64-bit targets).
    pub struct_size: u32,
    /// Must equal [`ABI_VERSION`].
    pub abi_version: u32,
    /// **Slot 0:** Declarative module registration (components, states, systems, observers, exports).
    pub register_module: Option<
        unsafe extern "C" fn(load_ctx: *mut LoadCtx, desc: *const ModuleDesc) -> KalpaResult,
    >,
    /// **Slot 1:** Init-time name/hash to dense [`HandleId`] lookup (`RESOLVE_KIND_*`).
    pub resolve_handle: Option<
        unsafe extern "C" fn(
            host_ctx: *const HostCtx,
            kind: u32,
            name: StrView,
            expected_hash: u64,
            out_id: *mut HandleId,
        ) -> KalpaResult,
    >,
    /// **Slot 2:** Unified sequential ([`FOR_EACH_SEQ`]) & parallel ([`FOR_EACH_PAR`]) chunk push.
    pub for_each_chunk: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            flags: u32,
            cb: ChunkCallbackFn,
            user_data: *mut c_void,
        ) -> KalpaResult,
    >,
    /// **Slot 3:** Reserved pull-iterator slot (returns [`KalpaResult::ERR_UNSUPPORTED`]; Kratu uses Slot 2 push).
    pub iter_next_chunk: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            out_chunk: *mut ChunkView,
        ) -> KalpaResult,
    >,
    /// **Slot 4:** Pointer to a declared POD singleton resource (`is_mut = 1` marks resource changed).
    pub res_ptr:
        Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, res_idx: u32, is_mut: u8) -> *mut u8>,
    /// **Slot 5:** O(1) random entity component lookup (`is_mut = 1` stamps changed & summary ticks).
    pub entity_get: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            query_idx: u32,
            entity: EntityBits,
            term_idx: u32,
            is_mut: u8,
        ) -> *mut u8,
    >,
    /// **Slot 6:** Grow or flush a worker-local 16-byte-aligned [`CmdBuf`] slab.
    pub cmd_flush_or_grow: Option<
        unsafe extern "C" fn(
            sys_ctx: *mut SysCtx,
            cmd_buf: *mut CmdBuf,
            min_bytes: usize,
        ) -> KalpaResult,
    >,
    /// **Slot 7:** Per-module isolated heap allocation (`TalcLock` `ModHeap`; Kratu JIT uses zero heap).
    pub mem_alloc:
        Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, size: usize, align: usize) -> *mut u8>,
    /// **Slot 8:** Per-module isolated heap reallocation.
    pub mem_realloc: Option<
        unsafe extern "C" fn(
            mod_ctx: *mut ModCtx,
            ptr: *mut u8,
            old_size: usize,
            align: usize,
            new_size: usize,
        ) -> *mut u8,
    >,
    /// **Slot 9:** Per-module isolated heap deallocation.
    pub mem_dealloc:
        Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, ptr: *mut u8, size: usize, align: usize)>,
    /// **Slot 10:** Reserved async task-pool slot (returns [`KalpaResult::ERR_UNSUPPORTED`]).
    pub spawn_task: Option<
        unsafe extern "C" fn(
            mod_ctx: *mut ModCtx,
            pool_kind: u32,
            task_fn: TaskFn,
            args_ptr: *const u8,
            args_len: usize,
        ) -> KalpaResult,
    >,
    /// **Slot 11:** Synchronous cross-module / helper DLL call (zero per-call atomics; unloads defer to `ModLifecycleFlush`).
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
    /// **Slot 12:** Structured tracing log (`LOG_LEVEL_*`) or guest fault trigger ([`LOG_LEVEL_FAULT`]).
    pub log_or_fault: Option<
        unsafe extern "C" fn(host_ctx: *const HostCtx, level: u32, target: StrView, msg: StrView),
    >,
}

// ============================================================================
// 8. Compile-Time Wire Layout Assertions (Zero Implicit Padding)
// ============================================================================

#[cfg(target_pointer_width = "64")]
assert_abi_layouts!(
    StrView            : (16,  8) [ptr = 0, len = 8],
    InlineStr<32>      : (36,  4),
    InlineStr<64>      : (68,  4) [len = 0, bytes = 4],
    InlineStr<128>     : (132, 4),
    HandleId           : (4,   4),
    EntityBits         : (8,   8),
    SysCtxHeader       : (8,   4) [obs_flags = 0, _pad = 4],
    TransformLayout    : (24,  4) [size = 0, align = 4, translation_offset = 8, rotation_offset = 12, scale_offset = 16, _pad = 20],
    ColView            : (32,  8) [ptr = 0, added_ticks = 8, changed_ticks = 16, stride = 24, flags = 28],
    CmdBuf             : (24,  8) [ptr = 0, cursor = 8, cap = 16],
    ChunkView          : (64,  8) [sys_ctx = 0, entities = 8, cols = 16, cmd_buf = 24, len = 32, col_count = 40, last_run_tick = 44, this_run_tick = 48, flags = 52, dirty_col_mask = 56],
    FieldDesc          : (40,  8) [name = 0, type_hash = 16, type_tag = 24, offset = 28, size = 32, align = 36],
    ComponentDesc      : (64,  8) [name = 0, schema_hash = 16, fields = 24, default_bytes = 32, required_comps = 40, size = 48, align = 52, flags = 56, field_count = 60, required_count = 62],
    StateDesc          : (48,  8) [name = 0, parent_state = 16, parent_variant = 32, variant_count = 36, default_variant = 40, _pad = 44],
    QueryTermDesc      : (8,   4) [component = 0, flags = 4],
    QueryDesc          : (16,  8) [terms = 0, term_count = 8, flags = 12],
    RelationTargetQueryEnv : (16, 8) [target_entity = 0, inner_user_data = 8],
    ResourceAccessDesc : (8,   4) [handle = 0, flags = 4],
    SystemDesc         : (128, 8) [name = 0, schedule_name = 16, set_name = 32, before_set = 48, after_set = 64, entry_fn = 80, queries = 88, resources = 96, schedule_state_handle = 104, schedule_state_variant = 108, when_state_handle = 112, when_state_variant = 116, query_count = 120, res_count = 122, flags = 124],
    ObserverDesc       : (64,  8) [name = 0, event_handle = 16, query_count = 20, target_entity = 24, entry_fn = 32, queries = 40, resources = 48, res_count = 56, flags = 60],
    ExportedFnDesc     : (32,  8) [name = 0, sig_hash = 16, func = 24],
    ModuleDesc         : (88,  8) [struct_size = 0, abi_version = 4, name = 8, components = 24, component_count = 32, state_count = 36, states = 40, systems = 48, system_count = 56, observer_count = 60, observers = 64, exports = 72, export_count = 80, _pad = 84],
    KalpaHostApi       : (112, 8) [struct_size = 0, abi_version = 4, register_module = 8, resolve_handle = 16, for_each_chunk = 24, iter_next_chunk = 32, res_ptr = 40, entity_get = 48, cmd_flush_or_grow = 56, mem_alloc = 64, mem_realloc = 72, mem_dealloc = 80, spawn_task = 88, call_exported = 96, log_or_fault = 104],
);

#[cfg(target_pointer_width = "32")]
assert_abi_layouts!(
    StrView            : (8,   4) [ptr = 0, len = 4],
    InlineStr<32>      : (36,  4),
    InlineStr<64>      : (68,  4) [len = 0, bytes = 4],
    InlineStr<128>     : (132, 4),
    HandleId           : (4,   4),
    EntityBits         : (8,   8),
    SysCtxHeader       : (8,   4) [obs_flags = 0, _pad = 4],
    TransformLayout    : (24,  4) [size = 0, align = 4, translation_offset = 8, rotation_offset = 12, scale_offset = 16, _pad = 20],
    ColView            : (20,  4) [ptr = 0, added_ticks = 4, changed_ticks = 8, stride = 12, flags = 16],
    CmdBuf             : (12,  4) [ptr = 0, cursor = 4, cap = 8],
    ChunkView          : (48,  8) [sys_ctx = 0, entities = 4, cols = 8, cmd_buf = 12, len = 16, col_count = 20, last_run_tick = 24, this_run_tick = 28, flags = 32, _wasm_pad = 36, dirty_col_mask = 40],
    FieldDesc          : (32,  8) [name = 0, type_hash = 8, type_tag = 16, offset = 20, size = 24, align = 28],
    ComponentDesc      : (48,  8) [name = 0, schema_hash = 8, fields = 16, default_bytes = 20, required_comps = 24, size = 28, align = 32, flags = 36, field_count = 40, required_count = 42, _wasm_pad = 44],
    StateDesc          : (32,  4) [name = 0, parent_state = 8, parent_variant = 16, variant_count = 20, default_variant = 24, _pad = 28],
    QueryTermDesc      : (8,   4) [component = 0, flags = 4],
    QueryDesc          : (12,  4) [terms = 0, term_count = 4, flags = 8],
    RelationTargetQueryEnv : (16, 8) [target_entity = 0, inner_user_data = 8, _wasm_pad = 12],
    ResourceAccessDesc : (8,   4) [handle = 0, flags = 4],
    SystemDesc         : (76,  4) [name = 0, schedule_name = 8, set_name = 16, before_set = 24, after_set = 32, entry_fn = 40, queries = 44, resources = 48, schedule_state_handle = 52, schedule_state_variant = 56, when_state_handle = 60, when_state_variant = 64, query_count = 68, res_count = 70, flags = 72],
    ObserverDesc       : (48,  8) [name = 0, event_handle = 8, query_count = 12, target_entity = 16, entry_fn = 24, queries = 28, resources = 32, res_count = 36, flags = 40, _wasm_pad = 44],
    ExportedFnDesc     : (24,  8) [name = 0, sig_hash = 8, func = 16, _wasm_pad = 20],
    ModuleDesc         : (56,  4) [struct_size = 0, abi_version = 4, name = 8, components = 16, component_count = 20, state_count = 24, states = 28, systems = 32, system_count = 36, observer_count = 40, observers = 44, exports = 48, export_count = 52],
    KalpaHostApi       : (60,  4) [struct_size = 0, abi_version = 4, register_module = 8, resolve_handle = 12, for_each_chunk = 16, iter_next_chunk = 20, res_ptr = 24, entity_get = 28, cmd_flush_or_grow = 32, mem_alloc = 36, mem_realloc = 40, mem_dealloc = 44, spawn_task = 48, call_exported = 52, log_or_fault = 56],
);

// ============================================================================
// 9. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// 16-byte-aligned stack backing buffer matching host `CmdBuf` slab alignment.
    #[repr(C, align(16))]
    struct AlignedBuf<const N: usize>([u8; N]);

    impl<const N: usize> AlignedBuf<N> {
        fn zeroed() -> Self {
            Self([0u8; N])
        }
    }

    fn read_u32_ne(buf: &[u8], off: usize) -> u32 {
        u32::from_ne_bytes(buf[off..off + 4].try_into().expect("u32 slice"))
    }

    fn read_u64_ne(buf: &[u8], off: usize) -> u64 {
        u64::from_ne_bytes(buf[off..off + 8].try_into().expect("u64 slice"))
    }

    /// Reads `(opcode, flags, payload_len, aux)` from a 16-byte-aligned `CmdHeader` at `off`.
    fn read_header(buf: &[u8], off: usize) -> (u8, u8, u32, u64) {
        (
            buf[off],
            buf[off + 1],
            read_u32_ne(buf, off + 4),
            read_u64_ne(buf, off + 8),
        )
    }

    /// Proves [`InlineStr::from_str_trunc`] never splits a multi-byte UTF-8 character and handles
    /// exact-fit and default-empty strings cleanly.
    ///
    /// Catches regressions where naive byte slicing (`&s.as_bytes()[..N]`) would corrupt UTF-8
    /// inside POD components such as `EntityName` or `SurfaceAssets`.
    #[test]
    fn inline_str_truncates_on_char_boundary() {
        // 'a' (1 B) + '😀' (4 B) exceeds capacity 4 -> must stop at byte 1 ("a").
        let s = InlineStr::<4>::from_str_trunc("a😀b");
        assert_eq!(s.as_str(), "a");
        assert_eq!(s.len, 1);

        let exact = InlineStr::<8>::from_str_trunc("kalpa");
        assert_eq!(exact.as_str(), "kalpa");
        assert_eq!(exact.len, 5);

        let def: InlineStr<32> = InlineStr::default();
        assert_eq!(def.as_str(), "");
    }

    /// Proves [`InlineStr::as_str`] never panics when reading untrusted guest POD memory that
    /// contains an out-of-bounds `len` or invalid UTF-8 byte sequence.
    ///
    /// Catches zero-panic violations when a buggy guest DLL writes corrupt bytes into a component.
    #[test]
    fn inline_str_handles_invalid_utf8_and_oversized_len() {
        let mut raw = InlineStr::<8>::from_str_trunc("ok");
        raw.bytes[2] = 0xFF; // invalid UTF-8 continuation
        raw.len = 999; // deliberately exceeds capacity 8
        assert_eq!(raw.as_str(), "ok");
    }

    /// Proves [`CmdWriter`] enforces 16-byte record/component framing across `Spawn`, `SpawnBatch`,
    /// `SetState`, `AddRelation`, and `DebugGizmo` — specifically verifying that `SpawnBatch` packs
    /// elements contiguously at exact `stride` and pads only the end of the column block.
    ///
    /// Catches alignment drift that would break zero-copy `OwningPtr` replay or misread `SpawnBatch`
    /// element strides inside `kalpa_runtime`.
    #[test]
    fn cmd_writer_encodes_aligned_records_and_spawn_batch() {
        let mut backing = AlignedBuf::<512>::zeroed();
        let mut writer = CmdWriter::new(&mut backing.0).expect("16B aligned");

        // 1. Spawn with temp_slot = 1 and a 5-byte component (padded to 16 B).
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

        // 2. SpawnBatch with 3 items of stride 5 (15 bytes -> padded to 16 B at block end, NOT per-item).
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

        // 3. SetState (forced transition -> flags == 1).
        writer
            .write(KalpaCmd::SetState {
                state: HandleId(3),
                next_variant: 2,
                force: true,
            })
            .expect("set_state fits");
        // 128 + Header(16) + Payload(16) = 160
        assert_eq!(writer.cursor(), 160);

        // 4. AddRelation (32 B payload) + DebugGizmo (48 B payload).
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

        // Inspect SpawnBatch wire bytes at offset 64.
        let slice = writer.written();
        let (op, flags, payload_len, aux) = read_header(slice, 64);
        assert_eq!(
            (op, flags, payload_len, aux),
            (CmdOpcode::SpawnBatch as u8, 0, 48, 0)
        );
        // CompHdr.byte_len at offset 64 + 16 (hdr) + 16 (prefix) + 4 (comp) = 100 must be exact 15 (3 * 5).
        assert_eq!(read_u32_ne(slice, 100), 15);
    }

    /// Proves [`CmdWriter`] rejects unaligned backing slices and fails transactionally (leaving
    /// `cursor` unchanged) when a record does not fit in the remaining slab capacity.
    ///
    /// Catches partial-record corruption when a guest hits slab capacity and must call Slot 6
    /// (`cmd_flush_or_grow`) before retrying the write.
    #[test]
    fn cmd_writer_rejects_unaligned_and_overflow_transactionally() {
        let mut unaligned = [0u8; 64];
        let offset = usize::from((unaligned.as_ptr() as usize).is_multiple_of(16));
        assert_eq!(
            CmdWriter::new(&mut unaligned[offset..]).err(),
            Some(KalpaResult::ERR_INVALID_ARG)
        );

        let mut small = AlignedBuf::<32>::zeroed();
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

    /// Proves all remaining [`CmdOpcode`] variants (`Despawn`, `Insert`, `Remove`, `InsertRes`,
    /// `RemoveRes`, `Trigger`, `SendMsg`, `Observe`, `RemoveRelation`), [`CmdOpcode::try_from`]
    /// round-tripping, and `SpawnBatch` byte-length validation match `CONTRACTS.md §1.6`.
    ///
    /// Catches payload-length, flag-offset, or discriminant drift across less-common opcodes.
    #[test]
    fn cmd_writer_encodes_all_remaining_opcodes_and_validates_batch() {
        for raw in 1u8..=14 {
            let op = CmdOpcode::try_from(raw).expect("valid opcode");
            assert_eq!(u8::from(op), raw);
            assert_eq!(CmdOpcode::from_u8(raw), Some(op));
        }
        assert_eq!(CmdOpcode::try_from(0), Err(KalpaResult::ERR_INVALID_ARG));
        assert_eq!(CmdOpcode::try_from(15), Err(KalpaResult::ERR_INVALID_ARG));

        let mut backing = AlignedBuf::<512>::zeroed();
        let mut w = CmdWriter::new(&mut backing.0).expect("aligned");

        let payload = [0xABu8; 3];
        let comp = CmdComp {
            comp: HandleId(4),
            align: 4,
            bytes: &payload,
        };
        let comps = [comp];

        w.write(KalpaCmd::Despawn {
            target: EntityTarget::Temp(2),
        })
        .expect("despawn");
        assert_eq!(w.cursor(), 32);

        w.write(KalpaCmd::Insert {
            target: EntityTarget::Existing(EntityBits(99)),
            comps: &comps,
        })
        .expect("insert");
        assert_eq!(w.cursor(), 96);

        w.write(KalpaCmd::Remove {
            target: EntityTarget::Existing(EntityBits(99)),
            comp: HandleId(4),
        })
        .expect("remove");
        assert_eq!(w.cursor(), 128);

        w.write(KalpaCmd::InsertRes { comp }).expect("insert_res");
        // Header(16) + align16(CompHdr(16) + 3) = 16 + 32 = 48 -> 176
        assert_eq!(w.cursor(), 176);

        w.write(KalpaCmd::RemoveRes { res: HandleId(5) })
            .expect("remove_res");
        assert_eq!(w.cursor(), 208);

        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(7)),
            event: HandleId(10),
            bytes: &payload,
        })
        .expect("trigger");
        // Header(16) + align16(16 + 3) = 48 -> 256
        assert_eq!(w.cursor(), 256);

        w.write(KalpaCmd::SendMsg {
            msg: HandleId(11),
            bytes: &payload,
        })
        .expect("send_msg");
        // Header(16) + align16(16 + 3) = 48 -> 304
        assert_eq!(w.cursor(), 304);

        w.write(KalpaCmd::Observe {
            target: EntityTarget::Temp(1),
            observer_idx: 3,
        })
        .expect("observe");
        assert_eq!(w.cursor(), 336);

        w.write(KalpaCmd::RemoveRelation {
            source: EntityTarget::Existing(EntityBits(1)),
            target: EntityTarget::Existing(EntityBits(2)),
            rel: HandleId(12),
        })
        .expect("remove_relation");
        assert_eq!(w.cursor(), 384);

        // Verify InsertRes exact payload_len (19, unpadded) and Observe target_kind byte at +28.
        let buf = w.written();
        assert_eq!(read_header(buf, 128).2, 19);
        assert_eq!(buf[304 + 28], ENTITY_REF_TEMP);
        assert_eq!(read_u64_ne(buf, 304 + 16), 1);

        // SpawnBatch with wrong byte length (expected 3 * 4 = 12, got 3) must fail cleanly.
        let bad_batch = [CmdBatchComp {
            comp: HandleId(1),
            stride: 4,
            align: 4,
            bytes: &payload,
        }];
        assert_eq!(
            w.write(KalpaCmd::SpawnBatch {
                count: 3,
                comps: &bad_batch,
            }),
            Err(KalpaResult::ERR_INVALID_ARG)
        );
        assert_eq!(w.cursor(), 384);
    }

    /// Proves [`CmdWriter::from_cmd_buf`] validates slab headers, supports zero-capacity slabs,
    /// and synchronizes `cmd_buf.cursor` back to the host struct after writes and on drop.
    ///
    /// Catches cursor desync bugs where the host replayer would read `cursor == 0` and silently
    /// skip commands written through a borrowed [`CmdBuf`].
    #[test]
    fn cmd_writer_from_cmd_buf_syncs_cursor_and_rejects_bad_headers() {
        // Zero-capacity slab with null ptr is allowed (first write returns ERR_OUT_OF_MEMORY).
        let mut empty = CmdBuf {
            ptr: core::ptr::null_mut(),
            cursor: 0,
            cap: 0,
        };
        // SAFETY: `cap == 0`, so `from_cmd_buf` never dereferences `ptr`.
        let mut ew = unsafe { CmdWriter::from_cmd_buf(&mut empty) }.expect("zero-cap ok");
        assert_eq!(
            ew.write(KalpaCmd::RemoveRes { res: HandleId(1) }),
            Err(KalpaResult::ERR_OUT_OF_MEMORY)
        );
        drop(ew);
        assert_eq!(empty.cursor, 0);

        // Non-zero cap with null ptr must fail with ERR_NULL_PTR.
        let mut null_slab = CmdBuf {
            ptr: core::ptr::null_mut(),
            cursor: 0,
            cap: 64,
        };
        // SAFETY: `from_cmd_buf` validates `ptr.is_null()` before creating any slice.
        let null_err = unsafe { CmdWriter::from_cmd_buf(&mut null_slab) }.err();
        assert_eq!(null_err, Some(KalpaResult::ERR_NULL_PTR));

        // Valid 16B-aligned slab syncs `cursor` back to `cmd_buf`.
        let mut backing = AlignedBuf::<128>::zeroed();
        let mut slab = CmdBuf {
            ptr: backing.0.as_mut_ptr(),
            cursor: 0,
            cap: backing.0.len(),
        };
        {
            // SAFETY: `backing.0` is 16B-aligned, uniquely borrowed for this scope, and 128 B long.
            let mut w = unsafe { CmdWriter::from_cmd_buf(&mut slab) }.expect("valid slab");
            w.write(KalpaCmd::RemoveRes { res: HandleId(42) })
                .expect("write fits");
            assert_eq!(w.cursor(), 32);
        }
        assert_eq!(slab.cursor, 32);
    }
}
