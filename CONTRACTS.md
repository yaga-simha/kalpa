# Kalpa & Kratu Concrete Interface Contracts (`CONTRACTS.md`)

> **Single Source of Truth for Parallel `/swarm` Execution:** Every worker reads **only** its crate `GEMINI.md` + the exact section below that owns its crate. Do NOT invent alternate struct names, field orders, opcode layouts, or trait signatures. If a contract change is genuinely needed, escalate to the Neon Orchestrator to update `CONTRACTS.md` *before* workers diverge.

---

## 1. `crates/kalpa_abi` (`#![no_std]`, 0 External Deps)

### 1.1 Constants, Result Codes & Opaque Handles
```rust
use core::{ffi::c_void, marker::{PhantomData, PhantomPinned}};

pub const ABI_VERSION: u32 = 0x0001_0000;
pub const KALPA_HOST_API_SLOT_COUNT: usize = 13;

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KalpaResult(pub u32);

impl KalpaResult {
    pub const OK: Self = Self(0);
    pub const ERR_INVALID_ARG: Self = Self(1);
    pub const ERR_NULL_PTR: Self = Self(2);
    pub const ERR_NOT_FOUND: Self = Self(3);
    pub const ERR_OUT_OF_MEMORY: Self = Self(4);
    pub const ERR_SCHEMA_MISMATCH: Self = Self(5);
    pub const ERR_SCHEDULE_LEASED: Self = Self(6);
    pub const ERR_UNSUPPORTED: Self = Self(7);
    pub const ERR_SIGNATURE_INVALID: Self = Self(8);
    pub const ERR_FAULT: Self = Self(9);
}

// Opaque host-owned context pointers (never dereferenced by guests; strictly scoped lifetimes).
macro_rules! opaque_ctx {
    ($($name:ident),* $(,)?) => {
        $(
            #[repr(C)]
            pub struct $name {
                _private: [u8; 0],
                _marker: PhantomData<(*mut u8, PhantomPinned)>,
            }
        )*
    };
}
opaque_ctx!(LoadCtx, HostCtx, SysCtx, ModCtx);
```

### 1.2 Core POD Wire Primitives (Zero Implicit Padding)
```rust
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StrView {
    pub ptr: *const u8,
    pub len: usize,
}

/// Fixed-capacity POD UTF-8 string.
/// INVARIANT: `N` MUST be a multiple of 4 (e.g. 32, 64, 128) so `size_of == 4 + N` with zero padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct InlineStr<const N: usize> {
    pub len: u32,
    pub bytes: [u8; N],
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HandleId(pub u32); // 1-based dense handle; 0 = invalid

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntityBits(pub u64); // Exact Bevy `Entity::to_bits()` (0 = invalid / null sentinel)

/// Runtime layout descriptor for host-native `#[repr(Rust)]` `bevy::transform::components::Transform`.
/// Exposed to ECS helper DLLs as a built-in read-only POD resource (Slot 4 `res_ptr`) — NEVER hardcode
/// `Transform` field offsets in C99 `kalpa_abi.h` or external DLLs (`-Zrandomize-layout` safe!).
/// Exact size: 24 bytes, align 4, zero padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TransformLayout {
    pub size: u32,
    pub align: u32,
    pub translation_offset: u32,
    pub rotation_offset: u32,
    pub scale_offset: u32,
    pub _pad: u32,
}
```

### 1.3 Cache-Line-Aligned `ChunkView` (64 B), `ColView` (32 B), `CmdBuf` (16 B-Aligned) & Callbacks
```rust
pub const COL_FLAG_READ: u32 = 1 << 0;
pub const COL_FLAG_WRITE: u32 = 1 << 1;
pub const COL_FLAG_UNTRACKED: u32 = 1 << 2;
pub const COL_FLAG_SPARSE: u32 = 1 << 3;
pub const COL_FLAG_OPTIONAL: u32 = 1 << 4;

// QueryTermDesc filter flags (upper bits, orthogonal to COL_FLAG_*)
pub const TERM_FILTER_WITH: u32 = 1 << 8;
pub const TERM_FILTER_WITHOUT: u32 = 1 << 9;
pub const TERM_FILTER_CHANGED: u32 = 1 << 10;
pub const TERM_FILTER_ADDED: u32 = 1 << 11;

// QueryDesc kind flags
pub const QUERY_KIND_ECS: u32 = 0;
pub const QUERY_KIND_MESSAGE: u32 = 1 << 0; // Reads host-managed contiguous double-buffered `DynamicMessageQueue` slices via ChunkView (Bevy's `Messages<M>` interleaves private `MessageInstance<M>`)
pub const QUERY_KIND_RELATION_TARGET: u32 = 1 << 1; // Target-side relationship traversal (`terms[0].component` = Relation/ChildOf HandleId; `user_data` = `*const RelationTargetQueryEnv`)

/// User-data envelope passed to Slot 2 (`for_each_chunk`) for `QUERY_KIND_RELATION_TARGET` (`16 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RelationTargetQueryEnv {
    pub target_entity: EntityBits,
    pub inner_user_data: *mut c_void,
    #[cfg(target_pointer_width = "32")]
    pub _wasm_pad: u32,
}

// Slot 2 `for_each_chunk` execution flags & `ChunkCallbackFn -> u64` control bit
pub const FOR_EACH_SEQ: u32 = 0;       // Sequential push on calling thread (deterministic order)
pub const FOR_EACH_PAR: u32 = 1 << 0;  // Parallel push across host Bevy `ComputeTaskPool`
pub const CHUNK_STOP: u64 = 1 << 63;   // Early-exit flag in `ChunkCallbackFn -> u64` (columns `0..=62` occupy bits `0..=62`)

/// Exact size: 32 bytes (half cache line), align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ColView {
    pub ptr: *mut u8,            // Dense base ptr (or `*const *mut u8` from reusable worker scratch if SPARSE); null if absent OPTIONAL
    pub added_ticks: *const u32, // Added-tick array ptr (null unless TERM_FILTER_ADDED)
    pub changed_ticks: *mut u32, // Change-tick array ptr (null unless WRITE or TERM_FILTER_CHANGED)
    pub stride: u32,             // Element byte size
    pub flags: u32,              // COL_FLAG_* | TERM_FILTER_*
}

/// 16-byte-aligned host-arena command buffer slab (zero-copy `OwningPtr` replay; exact size: 24 bytes, align 8).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdBuf {
    pub ptr: *mut u8,        // 16-byte aligned host-arena slab base
    pub cursor: usize,       // Current byte offset written (always 16-byte aligned between records)
    pub cap: usize,          // Slab byte capacity
}

/// Exact size: 64 bytes (1 cache line), align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ChunkView {
    pub sys_ctx: *mut SysCtx,        // Thread-safe per-worker `WorkerSysCtx` (Slots 4/5/6/11/12 + nested queries)
    pub entities: *const EntityBits, // Contiguous Bevy `Table::entities()` slice (null for QUERY_KIND_MESSAGE)
    pub cols: *const ColView,        // Array of `col_count` ColViews (max 63: bits `0..=62`)
    pub cmd_buf: *mut CmdBuf,        // Thread-local 16B-aligned host-arena CmdBuf slab
    pub len: usize,                  // Number of rows in this chunk
    pub col_count: u32,              // Number of columns (`<= 63`; bit 63 of return mask is `CHUNK_STOP`)
    pub last_run_tick: u32,          // Bevy system `last_run` `Tick::get()` for Changed/Added predicates
    pub this_run_tick: u32,          // Bevy system `this_run` `Tick::get()` for selective dirty writes
    pub flags: u32,                  // Chunk metadata flags (`QUERY_KIND_MESSAGE`, etc.)
    pub dirty_col_mask: u64,         // Reserved pull-path dirty mask (Slot 2 push returns `u64` directly from `ChunkCallbackFn`)
}

/// Callback invoked by host during Slot 2 (`for_each_chunk` — both `FOR_EACH_SEQ` and `FOR_EACH_PAR`).
/// Bits `0..=62` report modified columns (`Column::get_summary_tick()` bumped once per chunk when `Some`);
/// bit `63` (`CHUNK_STOP`) signals early termination (e.g. `.any(...)`) WITHOUT losing that chunk's dirty bits!
pub type ChunkCallbackFn = unsafe extern "C" fn(chunk: *const ChunkView, user_data: *mut c_void) -> u64;

/// Callback executed on host `AsyncComputeTaskPool` / `IoTaskPool` during Slot 10 (`spawn_task`).
pub type TaskFn = unsafe extern "C" fn(mod_ctx: *mut ModCtx, args_ptr: *const u8, args_len: usize);

/// System entry callback invoked by Bevy scheduler for each registered system.
pub type SystemEntryFn = unsafe extern "C" fn(sys_ctx: *mut SysCtx);

/// Observer entry callback invoked on immediate `Event` / `EntityEvent` triggers.
pub type ObserverEntryFn = unsafe extern "C" fn(
    sys_ctx: *mut SysCtx,
    target: EntityBits,
    event_ptr: *const u8,
    event_len: usize,
);

/// Exported cross-module / helper DLL function signature (Slot 11).
pub type ExportedEntryFn = unsafe extern "C" fn(
    sys_ctx: *mut SysCtx,
    args_ptr: *const u8,
    args_len: usize,
    ret_ptr: *mut u8,
    ret_cap: usize,
    out_ret_len: *mut usize,
) -> KalpaResult;
```

### 1.4 Frozen 13-Slot `KalpaHostApi` (`0..=12`, Exact Size: `112 B` on 64-Bit, Align `8`)
```rust
#[repr(C)]
#[derive(Copy, Clone)]
pub struct KalpaHostApi {
    pub struct_size: u32,
    pub abi_version: u32,
    // Slot 0: Declarative module registration
    pub register_module: Option<unsafe extern "C" fn(load_ctx: *mut LoadCtx, desc: *const ModuleDesc) -> KalpaResult>,
    // Slot 1: Init-time name/hash -> dense HandleId lookup (kind: 0=Comp,1=Res,2=Event,3=Msg,4=Rel,5=State,6=Fn)
    pub resolve_handle: Option<unsafe extern "C" fn(host_ctx: *const HostCtx, kind: u32, name: StrView, expected_hash: u64, out_id: *mut HandleId) -> KalpaResult>,
    // Slot 2: Unified sequential (`FOR_EACH_SEQ`) & ComputeTaskPool parallel (`FOR_EACH_PAR`) chunk push (ECS & QUERY_KIND_MESSAGE)
    pub for_each_chunk: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, query_idx: u32, flags: u32, cb: ChunkCallbackFn, user_data: *mut c_void) -> KalpaResult>,
    // Slot 3: Reserved pull-iterator slot for external C/Rust helpers (`ERR_UNSUPPORTED` in Run 1; Kratu uses Slot 2 push exclusively)
    pub iter_next_chunk: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, query_idx: u32, out_chunk: *mut ChunkView) -> KalpaResult>,
    // Slot 4: Declared POD singleton resource pointer (mapped statically via SystemDesc/ObserverDesc `resources`)
    pub res_ptr: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, res_idx: u32, is_mut: u8) -> *mut u8>,
    // Slot 5: O(1) random entity component lookup (`is_mut = 0` read-only; `is_mut = 1` stamps entity `changed_tick` + column `summary_tick`)
    pub entity_get: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, query_idx: u32, entity: EntityBits, term_idx: u32, is_mut: u8) -> *mut u8>,
    // Slot 6: Grow or flush thread-local 16B-aligned CmdBuf slab
    pub cmd_flush_or_grow: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, cmd_buf: *mut CmdBuf, min_bytes: usize) -> KalpaResult>,
    // Slots 7..=9: Per-module isolated ModHeap for stateful Rust helper DLLs (talc v5 TalcLock; Kratu JIT itself is 100% zero-heap!)
    pub mem_alloc: Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, size: usize, align: usize) -> *mut u8>,
    pub mem_realloc: Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, ptr: *mut u8, old_size: usize, align: usize, new_size: usize) -> *mut u8>,
    pub mem_dealloc: Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, ptr: *mut u8, size: usize, align: usize)>,
    // Slot 10: Reserved async task-pool slot (`ERR_UNSUPPORTED` in Run 1; avoids async UAF / epoch-drain complexity until needed)
    pub spawn_task: Option<unsafe extern "C" fn(mod_ctx: *mut ModCtx, pool_kind: u32, task_fn: TaskFn, args_ptr: *const u8, args_len: usize) -> KalpaResult>,
    // Slot 11: Synchronous cross-module / Rust helper DLL / host service call (ZERO per-call atomics; unloads defer to ModLifecycleFlush!)
    pub call_exported: Option<unsafe extern "C" fn(sys_ctx: *mut SysCtx, fn_handle: HandleId, args_ptr: *const u8, args_len: usize, ret_ptr: *mut u8, ret_cap: usize, out_ret_len: *mut usize) -> KalpaResult>,
    // Slot 12: Structured tracing log (0=TRACE..4=ERROR) or module fault trigger (0xFF)
    pub log_or_fault: Option<unsafe extern "C" fn(host_ctx: *const HostCtx, level: u32, target: StrView, msg: StrView)>,
}
```
*Required in `kalpa_abi`: `const _: () = { assert!(size_of::<...>() == ...); assert!(offset_of!(...) == ...); };` for every `#[repr(C)]` struct, plus matching strict C99/C11 `include/kalpa_abi.h` (which intentionally omits `#[repr(Rust)]` host `Transform`).*

### 1.5 Declarative `ModuleDesc` Family (Slot 0 — Zero Implicit Padding)
```rust
/// Complete POD field type tags (`0..=21`) paired with recursive canonical `type_hash` (FNV-1a 64-bit).
/// Exact size: 40 bytes, align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FieldDesc {
    pub name: StrView,
    pub type_hash: u64, // FNV-1a 64-bit hash of canonical recursive Kratu type (e.g. "[vec4;8]", "Option<Entity>", "demo::Team")
    pub type_tag: u32,  // 0=Bool,1=U8,2=I8,3=U16,4=I16,5=U32,6=I32,7=U64,8=I64,9=F32,10=F64,11=Vec2,12=Vec3,13=Vec4,14=Quat,15=Mat4,16=Entity,17=InlineStr,18=Array,19=Struct,20=Enum,21=Option
    pub offset: u32,
    pub size: u32,
    pub align: u32,
}

/// Exact size: 64 bytes (1 cache line), align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ComponentDesc {
    pub name: StrView,
    pub schema_hash: u64,
    pub fields: *const FieldDesc,
    pub default_bytes: *const u8,      // `size` bytes (or null for 0-sized tags / all-zero default); initializes `resource`s & `require(...)`!
    pub required_comps: *const HandleId, // Registered at runtime via Bevy `RequiredComponentsRegistrator::register_required_dynamic_with`
    pub size: u32,
    pub align: u32,
    pub flags: u32, // 0=Dense, 1=Sparse, 2=Resource, 4=GlobalEvent, 8=Message, 16=Relation, 32=State, 64=EntityEvent, 128=OpaqueRes (`1 << 7`)
    pub field_count: u16,
    pub required_count: u16,
}

/// Exact size: 48 bytes, align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct StateDesc {
    pub name: StrView,
    pub parent_state: StrView, // empty for root State; non-empty for SubState
    pub parent_variant: u32,
    pub variant_count: u32,
    pub default_variant: u32,
    pub _pad: u32,
}

/// Exact size: 8 bytes, align 4, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryTermDesc {
    pub component: HandleId,
    pub flags: u32, // COL_FLAG_* | TERM_FILTER_*
}

/// Exact size: 16 bytes, align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QueryDesc {
    pub terms: *const QueryTermDesc,
    pub term_count: u32,
    pub flags: u32, // QUERY_KIND_ECS (0), QUERY_KIND_MESSAGE (1<<0; term[0].component = Message HandleId), or QUERY_KIND_RELATION_TARGET (1<<1; term[0].component = Relation/ChildOf HandleId)
}

/// Declares a Res<T> / ResMut<T> access for Bevy `FilteredAccessSet` soundness and Slot 4 `res_idx` mapping.
/// Exact size: 8 bytes, align 4, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ResourceAccessDesc {
    pub handle: HandleId,
    pub flags: u32, // COL_FLAG_READ | COL_FLAG_WRITE
}

pub const SYS_FLAG_PARALLEL: u32 = 1 << 0;
pub const SYS_FLAG_ONCE_POST: u32 = 1 << 1; // Queued on permanent `OncePost` anchor (after KalpaDynamicSet; default for `once`)
pub const SYS_FLAG_ONCE_PRE: u32 = 1 << 2;  // Queued on permanent `OncePre` anchor (before KalpaDynamicSet)

/// Exact size: 128 bytes (2 cache lines), align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SystemDesc {
    pub name: StrView,
    pub schedule_name: StrView, // "Startup", "PreUpdate", "Update", "FixedUpdate", "PostUpdate", "Last", "OnEnter", or "OnExit"
    pub set_name: StrView,      // empty if none
    pub before_set: StrView,    // empty if none
    pub after_set: StrView,     // empty if none
    pub entry_fn: Option<SystemEntryFn>,
    pub queries: *const QueryDesc,
    pub resources: *const ResourceAccessDesc,
    pub schedule_state_handle: HandleId, // non-zero when `schedule_name` is "OnEnter" or "OnExit" (target state of transition)
    pub schedule_state_variant: u32,     // target variant of `OnEnter(S::V)` / `OnExit(S::V)`
    pub when_state_handle: HandleId,     // 0 if unconditional; non-zero -> `run_if` `DynamicStates` active variant matches
    pub when_state_variant: u32,
    pub query_count: u16,
    pub res_count: u16,
    pub flags: u32,                      // SYS_FLAG_*
}

pub const OBS_FLAG_TEMPLATE: u32 = 1 << 0;  // Inactive observer template attached per-entity by CmdOpcode::Observe
pub const OBS_FLAG_ON_ADD: u32 = 1 << 1;    // Bevy `Add<C>` lifecycle observer (`event_handle` = Component HandleId)
pub const OBS_FLAG_ON_REMOVE: u32 = 1 << 2; // Bevy `Remove<C>` lifecycle observer (`event_handle` = Component HandleId)

pub const OBS_CTX_STOP_PROPAGATE: u32 = 1 << 0; // Written by guest observer at offset 0 of SysCtx to halt EntityEvent bubbling

/// Exact size: 8 bytes, align 4, zero implicit padding.
/// Placed at offset 0 of host `WorkerSysCtx` (`#[repr(C)]`) behind `*mut SysCtx`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SysCtxHeader {
    pub obs_flags: u32,
    pub _pad: u32,
}

/// Exact size: 16 bytes, align 8. Payload of `CmdOpcode::Observe`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdObservePayload {
    pub target_ref: u64,   // EntityBits (ENTITY_REF_EXISTING) or 1-based TempSlot (ENTITY_REF_TEMP)
    pub observer_idx: u32, // Module-local ObserverDesc index (OBS_FLAG_TEMPLATE)
    pub target_kind: u8,   // ENTITY_REF_EXISTING | ENTITY_REF_TEMP
    pub _pad: [u8; 3],
}

/// Exact size: 64 bytes (1 cache line), align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ObserverDesc {
    pub name: StrView,
    pub event_handle: HandleId,
    pub query_count: u32,
    pub target_entity: EntityBits, // 0 = global observer; non-zero = static entity-targeted
    pub entry_fn: Option<ObserverEntryFn>,
    pub queries: *const QueryDesc,
    pub resources: *const ResourceAccessDesc,
    pub res_count: u32,
    pub flags: u32, // OBS_FLAG_*
}

/// Exact size: 32 bytes, align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ExportedFnDesc {
    pub name: StrView,
    pub sig_hash: u64,
    pub func: Option<ExportedEntryFn>,
}

/// Exact size: 88 bytes, align 8, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ModuleDesc {
    pub struct_size: u32,
    pub abi_version: u32,
    pub name: StrView,
    pub components: *const ComponentDesc,
    pub component_count: u32,
    pub state_count: u32,
    pub states: *const StateDesc,
    pub systems: *const SystemDesc,
    pub system_count: u32,
    pub observer_count: u32,
    pub observers: *const ObserverDesc,
    pub exports: *const ExportedFnDesc,
    pub export_count: u32,
    pub _pad: u32,
}
```

### 1.6 16-Byte-Aligned `CmdBuf` Record Framing, `TempSlot` Refs & `CmdOpcode` Layouts
Every record in `CmdBuf` starts on a **16-byte aligned offset** with a **16-byte `CmdHeader`**, followed by `payload_len` bytes padded up to the next **16-byte boundary**. Within `Spawn`, `SpawnBatch`, and `Insert`, every component payload also starts on a **16-byte boundary**, allowing **zero-copy `OwningPtr`** directly into Bevy's `EntityWorldMut::insert_by_ids` (with aligned host scratch fallback only if an exotic component has `align > 16`).

```rust
pub const ENTITY_REF_ROOT: u8 = 0;     // No parent / global target
pub const ENTITY_REF_EXISTING: u8 = 1; // `ref_bits` is an existing `EntityBits`
pub const ENTITY_REF_TEMP: u8 = 2;     // `ref_bits` is a 1-based `temp_slot` spawned earlier in this CmdBuf

/// Exact size: 16 bytes, align 8, zero padding (payload starts at +16, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdHeader {
    pub opcode: u8,       // CmdOpcode discriminant
    pub flags: u8,
    pub reserved: u16,
    pub payload_len: u32, // Exact byte length of payload (excluding 16B tail padding)
    pub aux: u64,         // Opcode-specific auxiliary metadata (0 if unused)
}

/// 16-byte component entry header inside Spawn / Insert payloads so `raw_bytes` starts 16B-aligned.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdCompHeader {
    pub comp: HandleId,
    pub byte_len: u32,
    pub align: u32,
    pub _pad: u32,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CmdOpcode {
    // payload (starts 16B-aligned):
    //   [parent_ref: u64, temp_slot: u32 (0=none, 1..=N assigns Entity into replay temp table),
    //    comp_count: u32] (16 B) — `CmdHeader.flags` carries `parent_kind` (ENTITY_REF_*)
    //   followed by `comp_count` × [CmdCompHeader (16B), raw_bytes..., pad to 16B]
    Spawn = 1,
    // payload: [count: u32, comp_count: u32, _pad: u64] (16 B)
    //   followed by `comp_count` × [CmdCompHeader (16B), contiguous `count * stride` bytes where `stride == exact size_of::<T>()` (NOT rounded to 16B; only pad end of the `count * stride` block to 16B)]
    SpawnBatch = 2,
    // payload: [entity_ref: u64, _pad: u64] — `CmdHeader.flags` carries `ENTITY_REF_EXISTING | ENTITY_REF_TEMP`
    Despawn = 3,
    // payload: [entity_ref: u64, comp_count: u32, _pad: u32] (16 B; `CmdHeader.flags` carries `ENTITY_REF_EXISTING | ENTITY_REF_TEMP`)
    //   followed by `comp_count` × [CmdCompHeader (16B), raw_bytes..., pad to 16B]
    Insert = 4,
    // payload: [entity_ref: u64, comp: HandleId, _pad: u32] (16 B; `CmdHeader.flags` carries `ENTITY_REF_EXISTING | ENTITY_REF_TEMP`; multi-remove emits N records)
    Remove = 5,
    // payload: [CmdCompHeader (16B), raw_bytes...]
    InsertRes = 6,
    // payload: [res: HandleId, _pad: [u32; 3]]
    RemoveRes = 7,
    // payload: [state: HandleId, next_variant: u32, _pad: u64] (`CmdHeader.flags = 0` -> `NextState::set_if_different`; `1` -> forced `NextState::set`)
    SetState = 8,
    // payload: [target_ref: u64, event: HandleId, byte_len: u32] (16 B; flags=target_kind) + [raw_bytes...]
    Trigger = 9,
    // payload: [msg: HandleId, byte_len: u32, _pad: u64] (16 B) + [raw_bytes...]
    SendMsg = 10,
    // Pointer-free dynamic observer attach referencing pre-declared `ModuleDesc.observers[observer_idx]`!
    // payload (16 B exact): [target_ref: u64, observer_idx: u32, target_kind: u8, _pad: [u8; 3]]
    Observe = 11,
    // payload (32 B): [source_ref: u64, target_ref: u64, rel: HandleId, source_kind: u8, target_kind: u8, _pad: [u8; 10]]
    AddRelation = 12,
    // payload (32 B): [source_ref: u64, target_ref: u64, rel: HandleId, source_kind: u8, target_kind: u8, _pad: [u8; 10]]
    RemoveRelation = 13,
    // payload (48 B): [kind: u8 (0=Line,1=Sphere,2=Aabb), _pad: [u8;3], radius: f32, p0: [f32;3], p1: [f32;3], color: [f32;4], _pad2: u32]
    DebugGizmo = 14,
}
```
`kalpa_abi` provides a thin zero-alloc `pub struct CmdWriter<'a>` (plus safe typed helper enum `KalpaCmd<'a>`) guaranteeing 16-byte record/component alignment so Rust helper DLLs and tests encode `CmdBuf` without manual pointer math; Kratu JIT lowers directly to inline writes matching the exact layouts above. Host `CmdBuf` replay MUST decode `EntityBits` via `Entity::try_from_bits(bits)` (zero-panic rule — never `Entity::from_bits`).

---

## 2. `crates/kalpa_sync` & `crates/kalpa_runtime` Public Contracts (Slice 1; ZERO UI / `bevy_feathers` / `bevy_egui` Deps)

### 2.1 Host Plugin, Dynamic States (`StateTransition`), Schedules, Transport & Logging (`#![forbid(unsafe_code)]`)
- **`crates/kalpa_sync` (`#![forbid(unsafe_code)]`, ~200 LOC, depends ONLY on `kalpa_abi` + `bevy`):** Single compiled source of truth for `SurfaceParams` (`48 B`), `ShaderUniforms` (`128 B`), `SurfaceAssets` (`792 B`), `SurfaceMaterialKey`, `MeshSource`, `LightParams`, `CameraParams`, `AbstractMaterial`, `SurfaceMaterialCache`, and `KalpaSyncPlugin`. Re-exported (`pub use kalpa_sync::*;`) by `kalpa_runtime` AND imported directly (`use kalpa_sync::{...};`) by graduated Kratu Rust plugins when rendering sync components are used — eliminating string-templated `MaterialExtension` duplication in `crates/kratu`!
- `pub struct KalpaPlugin { pub trust_mode: TrustMode }` (`TrustMode::Normal` default; `TrustMode::Signed([u8; 32])` enabled in Slice 4 under `feature = "signed-mods"`).
- `#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)] pub struct ModLifecycleFlush;` — inserted immediately after `Last` in `MainScheduleOrder`.
- **Non-Generic Dynamic State Runtime (`DynamicStates` + `KalpaDespawnOnExit`):** Because Bevy `0.20.1`'s `States`/`SubStates`/`OnEnter<S>`/`OnExit<S>`/`DespawnOnExit<S>` require a compile-time Rust enum `S`, `kalpa_runtime` executes dynamic `StateDesc` state machines via:
  1. `#[derive(Resource, Default, Debug)] pub struct DynamicStates` tracking per-`HandleId` `(current_variant: Option<u32>, pending_variant: Option<(u32, bool)>, parent: Option<(HandleId, u32)>, default_variant: u32)` (also mirroring `current_variant: u32` (`u32::MAX` if inactive `SubState`) in a tiny POD slot for `in_state(S::V)` reads).
  2. `#[repr(C)] #[derive(Component, Copy, Clone, Debug, PartialEq, Eq)] pub struct KalpaDespawnOnExit { pub state: HandleId, pub variant: u32 }` (**`8 B`, `align 4`**, zero padding) inserted when `DespawnOnExit(S::V)` appears in `spawn { ... }` / `insert(...)`.
  3. `kalpa_state_transition_system` registered inside Bevy's `StateTransition` schedule: applies queued `CmdOpcode::SetState` transitions (`set_if_different` when `flags == 0`, forced when `flags == 1`), cascades `SubState` activation/deactivation when `parent_state` enters/exits `parent_variant`, despawns entities matching `KalpaDespawnOnExit { state, variant: exited }`, and runs dynamic systems whose `SystemDesc` has `schedule_name == "OnExit"` / `"OnEnter"` and `(schedule_state_handle, schedule_state_variant)` matching the transition! Systems with non-zero `when_state_handle` run gated on `DynamicStates::is_in_state(when_state_handle, when_state_variant)`. *(In `kratu::transpile_rust`, all of these graduate 1-to-1 to native monomorphized Bevy `States`, `SubStates`, `OnEnter`, `OnExit`, and `DespawnOnExit`!)*
- `#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)] pub enum OncePhase { Pre, #[default] Post }` — selects between the two permanent anchors per target schedule: **`OncePre`** (`.before(KalpaDynamicSet)`) and **`OncePost`** (`.after(KalpaDynamicSet)`, default), each gated by `run_if(once_queue_non_empty)` with zero schedule rebuilds.
- **Fast-Path Hot-Swap vs. Topology Rebuild:** At `ModLifecycleFlush`, if a reloaded module's system names, schedules, and `FilteredAccessSet`s are unchanged, swap `SystemEntryFn` pointers **in-place** (zero Bevy `Schedule` rebuild). Rebuild the affected `Schedule` ONLY on topology/access changes or `ScheduleControl` reorders.
- `#[derive(Resource, Default, Debug, Clone)] pub struct SimTransport { pub paused: bool, pub step_once: bool }` — `pub fn sim_should_run(transport: Res<SimTransport>) -> bool` gates `FixedUpdate` / simulation systems; a `Last` cleanup system clears `step_once = false` after one stepped tick. Wired by any game's starter `bevy_feathers` HUD and/or keyboard shortcuts (as in `examples/sandbox`).
- `#[derive(Resource, Default, Debug, Clone)] pub struct ScheduleControl { pub entries: Vec<SystemControlEntry>, pub pending_reorder: bool }` — toggle via lock-free `Arc<AtomicBool>` (`enabled`); reorder applied at `ModLifecycleFlush`.
- `#[derive(Resource, Default, Debug, Clone)] pub struct LogRingBuffer` (cap 512) + `pub struct KalpaLogLayer` (`tracing_subscriber::Layer`) capturing both native Bevy `tracing` and Slot 12 guest logs to stdout/file.

### 2.2 Built-In Host POD Resources (`First` / `FixedFirst`) & Hot/Cold Sync Components (`crates/kalpa_sync`, `PostUpdate`)
- **Direct real Bevy components (ZERO sync copy):**
  - `bevy::transform::components::Transform` (`48 B`, `align 16`, `#[repr(Rust)]`): runtime `offset_of!` layout published in `HostSchema` (JIT) and as the read-only Slot 4 `TransformLayout` resource (helper DLLs).
  - `bevy::transform::components::GlobalTransform` (`64 B`, `align 16`, `readonly: true` in `HostSchema` wrapping `glam::Affine3A`): read-only world-space transform for `children [...]` hierarchies (`.translation()`, `.forward()`, `.right()`, `.up()`).
  - `EntityName(InlineStr<64>)` synced bidirectionally with native `bevy::prelude::Name` on `Spawn`/`Insert` replay and `Changed<Name>`, `KalpaDespawnOnExit { state: HandleId, variant: u32 }` (`8 B / 4 B`, written via `DespawnOnExit(State::Variant)`), and `AppExit` (`1 B` POD `0 = Success`, `1..=255 = Error(NonZero<u8>)` bridged to `Messages<AppExit>`).
- **Contextual Host POD Resources (`First` & `FixedFirst`):** `FrameTime { dt: f32, fixed_dt: f32, elapsed: f64, frame: u64 }` (refreshed in `First` from `Time<Virtual>` AND in `FixedFirst` from `Time<Fixed>`, restored after `FixedMain`, so `dt` and `elapsed` match Bevy's contextual `Res<Time>` across 0..N fixed sub-steps!), `InputSnapshot { keys_down: [u64; 4], keys_just_pressed: [u64; 4], mouse_buttons: u32, _pad: u32, cursor_pos: [f32; 2], cursor_delta: [f32; 2], scroll_delta: [f32; 2], gamepad_left_stick: [f32; 2], gamepad_right_stick: [f32; 2], gamepad_left_trigger: f32, gamepad_right_trigger: f32, gamepad_buttons: u32, gamepad_just_pressed: u32 }` (`128 B`, `align 8`), and `TransformLayout` (all `#[repr(C)]`, `Copy`, `Default`, `readonly: true`).
- **Hot/Cold Split Rendering & Scene POD Components (`PostUpdate`, `Changed<T>` — intentionally NO `#[derive(Reflect)]` since `InlineStr<N>` lives in zero-dep `kalpa_abi` and runtime `reflect_op`/auto-UI are banned):**
```rust
/// HOT per-frame PBR surface state. Exact size: 48 bytes (fits ONE 64B cache line!), align 4, zero padding.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct SurfaceParams {
    pub base_color: [f32; 4], // default: [1.0, 1.0, 1.0, 1.0]
    pub emissive: [f32; 4],   // default: [0.0, 0.0, 0.0, 0.0]
    pub metallic: f32,        // default: 0.0
    pub roughness: f32,       // default: 0.5
    pub unlit: u8,            // default: 0
    pub alpha_mode: u8,       // 0=Opaque, 1=Mask(0.5), 2=Blend, 3=Add
    pub cull_mode: u8,        // 0=Back, 1=Front, 2=None
    pub _pad: u8,
    pub shader_defs: u32,     // bitmask for shader specialization defs
}

/// Optional HOT custom shader uniforms. Exact size: 128 bytes (2 cache lines), align 4, zero padding.
/// Attach ONLY to entities whose custom `.wesl` shader reads `kalpa_params`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct ShaderUniforms {
    pub params: [[f32; 4]; 8],
}

/// COLD shader & texture asset paths. Exact size: 792 bytes, align 4, zero padding.
/// Kept in a separate ECS column so hot `SurfaceParams` loops never touch cold path strings!
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceAssets {
    pub vert_shader: InlineStr<128>,
    pub frag_shader: InlineStr<128>,
    pub tex_paths: [InlineStr<128>; 4],
}

/// Canonical hashable deduplication key for static/shared `SurfaceMaterialCache` entries
/// (normalizes `-0.0` -> `0.0` and hashes `f32::to_bits()`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceMaterialKey {
    pub base_color: [u32; 4],
    pub emissive: [u32; 4],
    pub metallic: u32,
    pub roughness: u32,
    pub flags: [u8; 4],
    pub shader_defs: u32,
    pub params: Option<[[u32; 4]; 8]>,
    pub assets: Option<SurfaceAssets>,
}
```
*(Plus `MeshSource { kind: u8, _pad: [u8; 3], dims: [f32; 4], path: InlineStr<128> }`, `LightParams { color: [f32; 4], intensity: f32, range: f32, shadows_enabled: u8, kind: u8, _pad: [u8; 2] }`, `CameraParams { clear_color: [f32; 4], fov_deg: f32, near: f32, far: f32, active: u8, _pad: [u8; 3] }`, and `EntityName(InlineStr<64>)`.)*

### 2.3 Single-Struct `AbstractMaterial`, COW/Weak Cache & Verified Bevy `0.20.1` WESL Bindings
- `pub type AbstractMaterial = ExtendedMaterial<StandardMaterial, KalpaShaderExt>;`
- `KalpaShaderExt` derives `Asset, TypePath, AsBindGroup, Debug, Clone` with:
  - `#[uniform(100)] pub params: [Vec4; 8]`
  - `#[texture(101)] #[sampler(102)] pub tex0: Option<Handle<Image>>` (through `107`/`108` for `tex3`)
  - `#[bind_group_data(KalpaShaderKey)]` storing `(vert_shader: Option<Handle<Shader>>, frag_shader: Option<Handle<Shader>>, cull_mode: u8, shader_defs: u32)`.
- **COW + `AssetId` `SurfaceMaterialCache` (Zero Animated VRAM Leak; Bevy `0.20.1` has NO `WeakHandle`):**
  - Static entities deduplicate via `HashMap<SurfaceMaterialKey, AssetId<AbstractMaterial>>` upgraded with **`assets.get_strong_handle(id)`** (pruning stale entries when `None`) for GPU instancing without holding strong refcounts in the cache.
  - When an entity's `SurfaceParams`/`ShaderUniforms` changes in `PostUpdate`: if its current `Handle<AbstractMaterial>` is shared (no `OwnedMaterialHandle` marker), **copy-on-write fork ONCE** into an entity-owned unique `Handle<AbstractMaterial>` (inserting internal marker `OwnedMaterialHandle`); on all subsequent animated frames, mutate that unique `Assets<AbstractMaterial>` entry **in-place** (zero new asset allocations, zero bind-group churn!).
- In `MaterialExtension::specialize(pipeline, descriptor, layout, key)`: override `descriptor.vertex.shader` / `descriptor.fragment.as_mut().shader` ONLY when `Some(handle)`.
- **VERIFIED Bevy `0.20.1` `.wesl` shader binding syntax** (do NOT hardcode `@group(2)` or `#{MATERIAL_BIND_GROUP}`!):
```wesl
import bevy_pbr::render::forward_io::VertexOutput;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;
```

### 2.4 Slice-1 Public Host Loader & `ModHeap` API (`kalpa_runtime::ffi`)
Frozen signatures so `runtime-ffi` and `helper-dll-fixture` compile cleanly against the same contract:
```rust
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModId(pub u64);

#[derive(thiserror::Error, Debug)]
pub enum ModLoadError {
    #[error("ABI version mismatch")] AbiMismatch,
    #[error("library load error: {0}")] Library(String),
    #[error("schema mismatch on component `{0}`")] SchemaMismatch(String),
    #[error("invalid Ed25519 signature")] InvalidSignature,
    #[error("module init failed: {0:?}")] InitFailed(KalpaResult),
    #[error("schedule currently leased")] ScheduleLeased,
}

// Host-side World extension (all mutations deferred or executed at ModLifecycleFlush):
pub trait KalpaWorldExt {
    fn load_native_dll(&mut self, path: &std::path::Path, heap_limit_bytes: usize) -> Result<ModId, ModLoadError>;
    #[cfg(feature = "kratu-jit")]
    fn load_compiled_kratu(&mut self, module: kratu::CompiledKratuModule, heap_limit_bytes: usize) -> Result<ModId, ModLoadError>;
    fn unload_mod(&mut self, id: ModId) -> Result<(), ModLoadError>;
    fn enqueue_once_fn(&mut self, schedule: &str, phase: OncePhase, entry: kalpa_abi::SystemEntryFn);
    fn trigger_once_systems(&mut self) -> usize;
    fn trigger_kalpa_entity_event<T: Copy + Send + Sync + 'static>(&mut self, event_name: &str, target: Entity, payload: &T);
    fn write_schema_manifest(&self, path: &std::path::Path) -> std::io::Result<()>;
}
```
- **`ModHeap` (`kalpa_runtime::ffi::mod_heap`):** Wraps top-level 2-param `talc::TalcLock<parking_lot::RawMutex, HostSlabSource>` (`talc = "5"` **`Source` trait**, NOT v4 `OomHandler`; `talc` & `parking_lot` share `lock_api = "0.4"`), growing slabs geometrically from `64 KiB` up to `limit_bytes` (default `16 MiB`) for stateful Rust helper `.cdylib`s (Kratu JIT itself is 100% zero-heap!). Slot 3 (`iter_next_chunk`) and Slot 10 (`spawn_task`) return `KalpaResult::ERR_UNSUPPORTED` in Run 1. Unload order at `ModLifecycleFlush`: `disarm systems/observers -> drop ModHeap slabs O(1) -> unsafe { jit.free_memory() } / drop Library`.
- **Resource-Scoped Field-Wise POD Migration (`ModLifecycleFlush`):** When a Kratu **`resource` singleton's** `schema_hash` changes on hot-reload, `kalpa_runtime` initializes a new buffer from `ComponentDesc.default_bytes` and `memcpy`s every field whose `(name, type_hash, size)` matches between old and new `FieldDesc[]` (`old_offset -> new_offset`), preserving live-tuned knobs in ~30 LOC with zero archetype moves. Resizing an existing `component` layout returns `ModLoadError::SchemaMismatch` (suppressing accidental `Add`/`Remove` observer churn across live tables; resolved on explicit `R` soft-reset).
- **Re-Entrant `System::apply_deferred` Replay, `MAX_OBSERVER_DEPTH = 16` & Persistent Message Cursors:** Dynamic systems report `System::has_deferred() -> true` and replay `CmdBuf` (including `CmdOpcode::SendMsg` into `DynamicMessageQueue`) inside `System::apply_deferred`. Synchronous observers (`Add<C>`, `Remove<C>`, `Event`, `EntityEvent`) triggered *during* `CmdBuf` replay allocate a fresh nested `CmdBuf` slab per observer invocation and drain inside a bounded re-entrant flush loop capped at **`MAX_OBSERVER_DEPTH = 16`** (`depth > 16` logs Slot 12 `error!` and aborts further nested replay cleanly without stack overflow). `DynamicMessageQueue` cursors persist across hot-reloads keyed by `(module_name, system_name, message_schema_hash)`.
- **Unified Slot 2 Push (`for_each_chunk`), Lazy `entity_get` Dirtying & Verified Bevy `0.20.1` Ticks:** `for_each_chunk` (`FOR_EACH_SEQ` or `FOR_EACH_PAR`) constructs a stack `WorkerSysCtx` (`&SharedSysData`, worker-local 16 B `CmdBuf`, reusable `Vec<*mut u8>` for `COL_FLAG_SPARSE` gather), registers dense Kratu components with `summary_tick = true` (`false` on `@sparse`) and required components via `RequiredComponentsRegistrator::register_required_dynamic_with` (initialized from `ComponentDesc.default_bytes`), asserts `size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4`, bumps `Column::get_summary_tick()` once per chunk when `Some` for set bits `0..=62` of `ChunkCallbackFn -> u64` (halting iteration cleanly if `CHUNK_STOP` bit `63` is set), and in Slot 5 `entity_get` stamps the entity's `changed_tick` + column `summary_tick` **only when `is_mut == 1`**.

---

## 3. `crates/kratu` Public Contracts (`#![forbid(unsafe_code)]`, ZERO `bevy*` Deps — Slice 2)

### 3.1 Compiler Pipeline & Safe JIT Handoff
```rust
pub struct HostTypeSchema {
    pub name: String,
    pub schema_hash: u64,
    pub size: u32,
    pub align: u32,
    pub readonly: bool, // true for host-owned FrameTime, InputSnapshot, TransformLayout (rejects `&mut R` in `sys`/`on`/`fsm`!)
    pub fields: Vec<HostFieldSchema>,
    /// Exact default byte image (e.g. `Transform::IDENTITY`, `SurfaceParams::default()`)
    /// so partial struct literals (`Transform { translation: ... }`) never produce zero-scale / NaN quaternions!
    pub default_bytes: Vec<u8>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

/// Structured compiler diagnostic shared by `kalpa_runtime` (terminal `tracing::error!`)
/// and Slice 5 `kratu-lsp`. Rendered in Rustc snippet style via pure-Rust `render()` (~70 LOC, ZERO extra crates!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,                                // e.g. "E0102", "E0205", "W0101"
    pub severity: Severity,
    pub span: core::ops::Range<usize>,                     // Primary UTF-8 byte span into source
    pub message: String,                                   // Short primary headline
    pub label: String,                                     // Inline `^^^^` caret annotation
    pub secondary: Option<(core::ops::Range<usize>, String)>, // Optional secondary span (`---- note`)
    pub help: Option<String>,                              // Optional actionable `= help: ...` fix-it
}

impl Diagnostic {
    /// Formats a descriptive Rustc-style error with file:line:col header, captured source line(s),
    /// `^^^^` primary caret, optional `----` secondary span, and `= help:` hint (pure Rust, zero deps).
    pub fn render(&self, file_name: &str, source: &str) -> String { /* ~70 LOC in crates/kratu/src/diagnostic.rs */ }
}

pub struct HostSchema {
    pub components: Vec<HostTypeSchema>, // Transform, GlobalTransform (readonly), SurfaceParams, ShaderUniforms, SurfaceAssets, MeshSource, LightParams, CameraParams, EntityName, DespawnOnExit
    pub resources: Vec<HostTypeSchema>,  // FrameTime (readonly), InputSnapshot (readonly), TransformLayout (readonly)
    pub messages: Vec<HostTypeSchema>,   // AppExit
    pub extern_fns: Vec<HostFnSig>,      // e.g. math::quat_from_euler(vec3) -> quat (direct-linked pure leaf symbols)
}

pub struct CompiledKratuModule {
    pub jit_module: cranelift_jit::JITModule,
    pub init_func: cranelift_module::FuncId,
    pub system_funcs: Vec<(String, cranelift_module::FuncId)>,
    pub metadata: KratuModuleMeta,
}

pub fn parse(source: &str) -> ParseOutput;
pub fn analyze(parse: &ParseOutput, schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>>;
pub fn compile_jit(mir: &MirModule, host_api_syms: &[(&str, *const u8)]) -> Result<CompiledKratuModule, KratuError>;
pub fn transpile_rust(mir: &MirModule) -> Result<String, KratuError>;
```

### 3.2 Concrete `MirModule` IR Contract (Shared by `kratu-frontend`, `kratu-jit`, `kratu-transpile`)
```rust
pub struct MirModule {
    pub name: String,
    pub imports: Vec<String>,
    pub components: Vec<MirComponent>, // explicit hot/cold components + desugared `fsm` enum components (NO magic @soa split!)
    pub resources: Vec<MirResource>,
    pub states: Vec<MirState>,
    pub relations: Vec<String>,
    pub events: Vec<MirEvent>,         // distinguishes global `event` (`flags = 4`) vs. `entity event` (`flags = 64`)
    pub messages: Vec<MirComponent>,
    pub systems: Vec<MirSystem>,       // pure schedule-independent system bodies (incl. single-query `fsm` transition bodies)
    pub schedules: Vec<MirScheduleEntry>, // decoupled `schedule { set / chain / once / external sys }` wiring over standard Bevy schedules + OnEnter/OnExit
    pub observers: Vec<MirObserver>,   // includes `OBS_FLAG_ON_ADD`, `OBS_FLAG_ON_REMOVE`
}

pub enum MirStmt {
    Let { name: String, ty: MirType, mutable: bool, expr: MirExpr },
    Assign { target: MirLValue, op: AssignOp, expr: MirExpr },
    Spawn(MirSpawn),                                // Standalone declarative `spawn { ... } children [...]` (TempSlot tree)
    SpawnBatch { count: u32, item: MirSpawn },      // Bounded `spawn_batch(0..N, |i| ...)`
    Insert { entity: MirExpr, comps: Vec<MirSpawnComp> }, // `insert(e, { ... })` -> CmdOpcode::Insert / try_insert
    Remove { entity: MirExpr, comps: Vec<String> }, // `remove<A, B>(e)` -> CmdOpcode::Remove / try_remove
    Despawn { entity: MirExpr },                    // `despawn(e)` -> CmdOpcode::Despawn / try_despawn
    SetState { state: String, variant: u32 },       // `set_state(S::V)` -> CmdOpcode::SetState (`set_if_different`)
    AddRelation { rel: String, src: MirExpr, dst: MirExpr },
    RemoveRelation { rel: String, src: MirExpr, dst: MirExpr },
    Trigger { target: Option<MirExpr>, event: String, payload: MirExpr },
    SendMsg { message: String, payload: MirExpr },
    QueryChain(MirQueryChain),                      // Fused fluent cascade (Slot 2 `for_each_chunk` push: ECS or QUERY_KIND_MESSAGE)
    Log { level: u8, fmt: String, args: Vec<MirExpr> },
    Assert { cond: MirExpr, msg: String },          // Non-crashing in `once` / dev
    DebugGizmo { kind: u8, args: Vec<MirExpr> },    // Stripped in Release / Transpile
    If { cond: MirExpr, then_body: Vec<MirStmt>, else_body: Vec<MirStmt> },
    Match { scrutinee: MirExpr, arms: Vec<(MirPattern, Vec<MirStmt>)> },
    ForRange { var: String, start: MirExpr, end: MirExpr, inclusive: bool, body: Vec<MirStmt> },
    Break,
    Continue,
    Return(Option<MirExpr>),
}

pub struct MirQueryChain {
    pub is_message: bool,                           // true -> `messages<M>()` lowered to QUERY_KIND_MESSAGE ChunkView
    pub terms: Vec<MirQueryTerm>,                   // includes With/Without/Changed/Added/Optional flags (max 63 columns)
    pub named_target: Option<MirExpr>,              // `.named(str_expr)` archetype + Name equality filter
    pub entity_target: Option<MirExpr>,             // `.entity(e)` (fetches `is_mut = 0` for guards, `is_mut = 1` lazily on write!)
    pub filter: Option<MirExpr>,                    // gates selective `Changed<T>` marking
    pub probe_label: Option<String>,                // stripped in Release / Transpile
    pub parallel: bool,                             // auto-inferred ONLY on command/message-free `.update`/`.count`/`.any`
    pub sink: MirSink,
    pub bind_result: Option<String>,                // e.g. `let n = query(...).update(...)` -> usize
}

pub enum MirSink {
    Update { body: Vec<MirStmt>, selective_dirty_cols: Vec<u32> },
    ForEach { body: Vec<MirStmt> },                 // Read-only single-pass row sink (emits commands/logs/gizmos)
    SpawnBatch { item: MirSpawn },
    Despawn,
    Trigger { event: String, payload: MirExpr, target: Option<MirExpr> },
    SendMsg { message: String, payload: MirExpr },
    Reduce { init: MirExpr, acc_name: String, expr: MirExpr },
    Count,
    Any { expr: MirExpr },                          // Sets `CHUNK_STOP` (`1u64 << 63`) on first matching row
}
```
- **JIT Backend Rules (`kratu-jit`):**
  - **100% Zero-Heap, Zero-Trap & Fuel-Bounded Cranelift IR (Mandatory):** Kratu JIT never calls Slots 7–10 (`<= 512 B` stack log scratch truncates cleanly on overflow) and NEVER emits Cranelift `trap`/`trapz`/`trapnz` or unguarded `sdiv`/`udiv`/`srem`/`urem` (`divisor == 0 -> Slot 12 error! + 0`; `MIN / -1 -> wrapping MIN`; `arr[i]` out-of-bounds `-> error! + clamp`; `loop_fuel: u32 = 65_536` across all `for` nesting depths).
  - **Slice 2 (Unified Slot 2 Push + Lazy `entity_get` + Direct-Linked Leaves):** Lower all fluent chains (parallel and sequential) via Slot 2 `for_each_chunk` (`FOR_EACH_PAR` / `FOR_EACH_SEQ`, using `CHUNK_STOP` for `.any()`), fetch `.entity(target)` via `entity_get(..., is_mut = 0)` for guards and `entity_get(..., is_mut = 1)` lazily inside actual write branches, lower `vec`/`quat` to scalar `f32` IR, and direct-link pure host/helper leaf symbols (`sinf`/`cosf`/`quat_from_euler`, zero `libc`).
  - **Slice 4 (Benchmark-Verified `F32X4` Upgrade & Profiler-Gated Minimax):** Upgrade hot vector lowering to Cranelift `f32x4` SIMD (full 16 B loads/stores restricted to 16 B-aligned `vec4`/`quat`/`mat4`; **`12 B vec3` MUST load/store strictly as `8 B` + `4 B`**). Inline minimax `sin`/`cos` IR is gated strictly on Criterion/Instruments proving direct-linked Rust `f32::sin`/`cos` leaf calls exceed the `≤ 1.15×` native budget.
- **Standalone Rust Transpiler Rules (`kratu-transpile`):** Lower `FrameTime` → `Res<Time>`/`Time<Fixed>`, `InputSnapshot` → `ButtonInput`, `EntityName` → `Name`, `Transform`/`GlobalTransform` → `Transform`/`GlobalTransform`, `DespawnOnExit` → `DespawnOnExit`, `AppExit` → `AppExit`, `entity event` → `#[derive(EntityEvent)]` (with `#[event_target] pub __kratu_target: Entity`) + `On<E>`, `on add<C>`/`on remove<C>` → `On<Add<C>>`/`On<Remove<C>>`, `relation` → paired `#[relationship]` + `#[relationship_target]`, `insert`/`remove`/`despawn` → `EntityCommands::try_insert`/`try_remove`/`try_despawn`, `set_state` → `NextState::set_if_different`, and `messages<M>()` → `MessageReader<M>`/`MessageWriter<M>`. When a module uses rendering sync components, emit `use kalpa_sync::{...};` and `app.add_plugins(kalpa_sync::KalpaSyncPlugin)` against the shared ~200-LOC `crates/kalpa_sync` crate (**zero string-templated `MaterialExtension` code and zero `kalpa_runtime` dependency**; pure-ECS scripts graduate with zero extra crate dependencies!).

---

## 4. `crates/kratu_lsp` Public Contracts (Slice 5 — Last Rung; `#![forbid(unsafe_code)]`, ZERO `bevy*`/`tokio`/`salsa`)

- Binary `kratu-lsp` speaks standard **LSP over stdio** via synchronous `lsp-server = "0.10"` + `lsp-types = "0.97"`.
- **In-scope (Slice 5):** Live `didChange`/`didSave` diagnostics (`kratu::parse` + `kratu::analyze` in `<1 ms`), hover cards (`#[repr(C)]` sizes/offsets, fluent-chain column types, `state`/`fsm` transitions), intellisense completions, go-to-definition, and document symbols.
- **Explicitly OUT OF SCOPE for Run 1 (Post-Slice-5 Stretch Goals):** Live debugger IPC sockets, remote runtime control, DAP breakpoint stepping, standalone `kalpa_workbench` crate, and auto-generated `FieldDesc` UI (starter game/app UI is built by the developer directly in `examples/sandbox` using native `bevy_feathers` alongside `KalpaPlugin`, augmented live by Kratu scripts).
