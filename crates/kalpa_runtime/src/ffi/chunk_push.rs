//! Unified Slot 2 `for_each_chunk` push iteration, Slot 4 `res_ptr`, and Slot 5 `entity_get`.
//!
//! # Intent
//!
//! Let compiled `.kratu` JIT functions and `.cdylib` modules iterate Bevy ECS archetypes and
//! message queues at native SoA speed **without** exposing Bevy's generic Rust query types across
//! the C-ABI.
//!
//! # How It Delivers
//!
//! ```text
//!  KalpaDynamicSystem / Observer / OnceEntry
//!     └── SharedSysData::exec_with_worker(...)
//!            └── stack WorkerSysCtx (*mut SysCtx)
//!                   ├── Slot 2 for_each_chunk:
//!                   │     ├── QUERY_KIND_MESSAGE -> DynamicMessageQueues (buf_a, buf_b)
//!                   │     ├── FOR_EACH_SEQ       -> push_table_chunk on current thread
//!                   │     └── FOR_EACH_PAR       -> Bevy ComputeTaskPool::scope (1 WorkerSysCtx/worker)
//!                   ├── Slot 4 res_ptr           -> singleton POD resource or DynamicStates slot
//!                   ├── Slot 5 entity_get        -> O(1) random entity component lookup
//!                   └── Slot 6 cmd_flush_or_grow -> grows worker-local 16 B OwnedCmdSlab
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Parallelism threshold:** `FOR_EACH_PAR` fans out onto `ComputeTaskPool::scope` when
//!   `matching_tables.len() > 1 && total_rows >= 64`; smaller queries stay single-threaded to avoid
//!   spawn overhead.
//! - **Bevy `0.20.1` `summary_tick` contract:**
//!   1. Before building `ColView`s for a table, [`should_skip_by_summary_tick`] checks `Changed<T>`
//!      terms against `col.get_summary_tick()`, skipping untouched archetypes in O(1).
//!   2. Each [`ChunkCallbackFn`] returns a `u64` bitmask: bits `0..=62` mark written columns whose
//!      `summary_tick` is bumped to `this_run` by [`stamp_dirty_summary_ticks`]; bit `63`
//!      ([`CHUNK_STOP`]) halts further chunk dispatch.
//!   3. Slot 5 (`entity_get`) stamps entity `changed_tick` and column `summary_tick` **only when
//!      `is_mut == 1`**; read-only lookups (`is_mut == 0`) leave ticks untouched.
//! - **Compile-time ABI proofs:** Asserts `UnsafeCell<Tick>` is `4 B / align 4` and `Entity`
//!   matches `EntityBits(u64)`.
//!
//! # Outcomes
//!
//! Guest callbacks receive contiguous SoA column pointers (`ColView`), per-row `added_ticks` /
//! `changed_ticks`, and a worker-local `CmdBuf` slab drained after execution with zero mutex
//! contention on the hot loop.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - Accessing raw Bevy column buffers (`get_data_unchecked`, `get_added_ticks_slice`,
//!   `get_changed_ticks_slice`) and `UnsafeWorldCell` component/resource pointers requires
//!   upholding the disjointness proved by `KalpaDynamicSystem::initialize`'s `FilteredAccessSet`.
//! - [`OwnedCmdSlab`] allocates 16-byte-aligned command buffers directly via `std::alloc`.
//! - Invoking guest `ChunkCallbackFn` crosses into JIT or `.cdylib` machine code.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Inside a guest ChunkCallbackFn: mutate column 0 and report dirty bit 0:
//! unsafe extern "C" fn cb(chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
//!     // mutate cols[0] and write chunk.this_run_tick into changed_ticks[i]
//!     1u64 << 0
//! }
//! ```

use core::alloc::Layout;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::{MaybeUninit, align_of, size_of};
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bevy::ecs::archetype::{Archetype, ArchetypeId};
use bevy::ecs::change_detection::{DetectChangesMut, Tick};
use bevy::ecs::component::ComponentId;
use bevy::ecs::storage::{Storages, Table, TableId, TableRow};
use bevy::ecs::world::WorldId;
use bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy::prelude::{ChildOf, Children, Entity};
use bevy::tasks::ComputeTaskPool;
use kalpa_abi::{
    CHUNK_STOP, COL_FLAG_OPTIONAL, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED, COL_FLAG_WRITE,
    ChunkCallbackFn, ChunkView, CmdBuf, ColView, EntityBits, ExportedEntryFn, FOR_EACH_PAR,
    HandleId, KalpaResult, QUERY_KIND_MESSAGE, QUERY_KIND_RELATION_TARGET, RelationTargetQueryEnv,
    SysCtx, TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TERM_FILTER_WITH, TERM_FILTER_WITHOUT,
};
use parking_lot::Mutex;

use super::registry::{DynamicMessageQueues, RelationEdges};
use crate::types::ModId;

/// Inline stack capacity for dense [`ColView`] descriptors (covers `<= 16` data columns with zero
/// heap allocations across sequential, nested, and parallel chunk pushes).
const STACK_COL_CAP: usize = 16;
/// Minimum row count to partition a single dense Bevy table across `ComputeTaskPool` workers.
const SINGLE_TABLE_PAR_MIN_ROWS: usize = 2048;
/// Parallel slice boundary alignment (`64` rows = `256 B` of `u32` ticks, preventing false sharing
/// across 128-byte Apple Silicon / 64-byte x86 cache lines).
const PAR_CHUNK_ALIGN_ROWS: usize = 64;
/// Minimum rows assigned to each parallel worker task when splitting a dense table.
const MIN_PAR_CHUNK_ROWS: usize = 512;

// ABI layout proofs: Bevy's `UnsafeCell<Tick>` must match the ABI's 4-byte `u32` tick arrays,
// and `Entity` must match `EntityBits(u64)` for zero-copy entity column exposure on little-endian.
const _: () = {
    assert!(size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4);
    assert!(size_of::<Entity>() == size_of::<EntityBits>());
    assert!(align_of::<Entity>() == align_of::<EntityBits>());
};

/// 16-byte-aligned host-owned slab backing a guest [`CmdBuf`].
///
/// The 16-byte alignment guarantees every `CmdHeader`, `CmdCompHeader`, and `<= 16 B`-aligned
/// component payload written by guests can be borrowed zero-copy during [`super::cmd_replay`].
pub(crate) struct OwnedCmdSlab {
    ptr: Option<NonNull<u8>>,
    pub(crate) cursor: usize,
    cap: usize,
    pub(crate) issuer_mod_id: Option<ModId>,
}

// SAFETY: `OwnedCmdSlab` uniquely owns its heap allocation; it is only moved across threads or
// accessed under exclusive `&mut` ownership.
unsafe impl Send for OwnedCmdSlab {}
// SAFETY: No interior mutability; `&OwnedCmdSlab` exposes only read-only views of immutable bytes.
unsafe impl Sync for OwnedCmdSlab {}

impl Default for OwnedCmdSlab {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl OwnedCmdSlab {
    /// Creates an empty, unallocated command slab (`ptr = None`, `cursor = 0`, `cap = 0`).
    pub(crate) fn empty() -> Self {
        Self {
            ptr: None,
            cursor: 0,
            cap: 0,
            issuer_mod_id: None,
        }
    }

    /// Exports the current `(ptr, cursor, cap)` header in C-ABI [`CmdBuf`] format.
    ///
    /// Empty slabs expose `NonNull::dangling()` rather than null so C-ABI writers always see a
    /// well-aligned sentinel pointer even before the first `grow`.
    pub(crate) fn as_cmd_buf(&self) -> CmdBuf {
        CmdBuf {
            ptr: self
                .ptr
                .map_or(NonNull::<u8>::dangling().as_ptr(), NonNull::as_ptr),
            cursor: self.cursor,
            cap: self.cap,
        }
    }

    /// Ensures at least `min_additional` free bytes remain beyond `self.cursor`, growing
    /// geometrically in 16-byte-aligned powers of two starting at 4 KiB.
    pub(crate) fn grow(&mut self, min_additional: usize) -> Result<(), KalpaResult> {
        let needed = self
            .cursor
            .checked_add(min_additional)
            .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        if needed <= self.cap {
            return Ok(());
        }
        let new_cap = needed.max(4096).next_power_of_two();
        let new_layout =
            Layout::from_size_align(new_cap, 16).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
        // SAFETY: `new_cap >= 4096 > 0` and alignment `16` is a non-zero power of two.
        let raw = unsafe { std::alloc::alloc(new_layout) };
        let Some(new_ptr) = NonNull::new(raw) else {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        };
        if let Some(old_ptr) = self.ptr {
            if self.cursor > 0 {
                // SAFETY: `old_ptr` contains `self.cursor <= self.cap` written bytes and `new_ptr`
                // is a freshly allocated disjoint block of `new_cap >= self.cursor` bytes.
                unsafe {
                    ptr::copy_nonoverlapping(old_ptr.as_ptr(), new_ptr.as_ptr(), self.cursor);
                }
            }
            if let Ok(old_layout) = Layout::from_size_align(self.cap, 16) {
                // SAFETY: `old_ptr` was previously allocated with `old_layout` in `grow`.
                unsafe { std::alloc::dealloc(old_ptr.as_ptr(), old_layout) };
            }
        }
        self.ptr = Some(new_ptr);
        self.cap = new_cap;
        Ok(())
    }

    /// Resets `cursor` to `0` while keeping the allocated slab capacity for steady-state reuse.
    #[inline]
    pub(crate) fn clear_keep_cap(&mut self) {
        self.cursor = 0;
    }

    /// Returns the allocated byte capacity of this slab.
    #[inline]
    pub(crate) fn cap(&self) -> usize {
        self.cap
    }

    /// Returns the bytes written by the guest so far (`0..self.cursor`).
    pub(crate) fn as_written_slice(&self) -> &[u8] {
        let Some(ptr) = self.ptr else {
            return &[];
        };
        if self.cursor == 0 {
            return &[];
        }
        // SAFETY: `ptr` is valid for `self.cursor <= self.cap` bytes written by the guest.
        unsafe { core::slice::from_raw_parts(ptr.as_ptr(), self.cursor) }
    }
}

impl Drop for OwnedCmdSlab {
    fn drop(&mut self) {
        if let Some(ptr) = self.ptr.take()
            && self.cap > 0
            && let Ok(layout) = Layout::from_size_align(self.cap, 16)
        {
            // SAFETY: `ptr` was allocated in `grow` with `layout` and `take()` ensures single free.
            unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
        }
    }
}

/// Pre-resolved query term metadata stored on a compiled dynamic system or observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledQueryTerm {
    pub(crate) handle: HandleId,
    pub(crate) comp_id: Option<ComponentId>,
    pub(crate) stride: u32,
    pub(crate) is_sparse: bool,
    pub(crate) flags: u32,
}

/// Pre-resolved query descriptor stored on a compiled dynamic system or observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledQuery {
    pub(crate) kind: u32,
    pub(crate) schema_hash: u64,
    pub(crate) terms: Vec<CompiledQueryTerm>,
    pub(crate) data_term_indices: Vec<usize>,
}

/// Pre-resolved resource or dynamic-state access metadata stored on a compiled system or observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledResAccess {
    pub(crate) handle: HandleId,
    pub(crate) comp_id: Option<ComponentId>,
    pub(crate) is_state: bool,
    pub(crate) state_slot_ptr: Option<usize>,
    pub(crate) writable: bool,
}

/// Immutable per-invocation context shared across parallel `ComputeTaskPool` workers.
pub(crate) struct SharedSysData<'w> {
    pub(crate) world_cell: UnsafeWorldCell<'w>,
    pub(crate) issuer_mod_id: Option<ModId>,
    pub(crate) mod_name: &'w str,
    pub(crate) sys_name: &'w str,
    pub(crate) last_run: Tick,
    pub(crate) this_run: Tick,
    pub(crate) queries: &'w [CompiledQuery],
    pub(crate) resources: &'w [CompiledResAccess],
    pub(crate) exported_fns: &'w [Option<ExportedEntryFn>],
    pub(crate) faulted: &'w AtomicBool,
    pub(crate) worker_cmds: Mutex<Vec<OwnedCmdSlab>>,
}

// SAFETY: `SharedSysData` exposes only read-only metadata, thread-safe atomics/mutexes, and
// Bevy's `UnsafeWorldCell`, whose disjoint component/resource access is guaranteed by
// `KalpaDynamicSystem::initialize`'s `FilteredAccessSet` (or exclusive `&mut World` on one-shots).
unsafe impl Sync for SharedSysData<'_> {}
// SAFETY: Same disjoint-access guarantee as `Sync`.
unsafe impl Send for SharedSysData<'_> {}

/// Per-query incremental archetype/table match cache (mirrors Bevy `QueryState` generation gating).
#[derive(Default)]
struct QueryMatchEntry {
    arch_len: usize,
    tables: Vec<TableId>,
    archetypes: Vec<ArchetypeId>,
}

/// Cached archetype/table matches across all queries of one [`CompiledQuery`] slice so steady-state
/// ticks skip O(all_world_archetypes) scans when no new Bevy archetypes were created.
#[derive(Default)]
struct QueryMatchCache {
    world_id: Option<WorldId>,
    queries_ptr: usize,
    queries_len: usize,
    entries: Vec<QueryMatchEntry>,
}

impl QueryMatchCache {
    #[inline]
    fn clear(&mut self) {
        self.world_id = None;
        self.queries_ptr = 0;
        self.queries_len = 0;
        for e in &mut self.entries {
            e.arch_len = 0;
            e.tables.clear();
            e.archetypes.clear();
        }
    }

    #[inline]
    fn entry_mut(
        &mut self,
        world_id: WorldId,
        queries: &[CompiledQuery],
        query_idx: usize,
    ) -> &mut QueryMatchEntry {
        let ptr = queries.as_ptr() as usize;
        let len = queries.len();
        if self.world_id != Some(world_id) || self.queries_ptr != ptr || self.queries_len != len {
            for e in &mut self.entries {
                e.arch_len = 0;
                e.tables.clear();
                e.archetypes.clear();
            }
            self.world_id = Some(world_id);
            self.queries_ptr = ptr;
            self.queries_len = len;
        }
        if self.entries.len() <= query_idx {
            self.entries.resize_with(query_idx + 1, Default::default);
        }
        &mut self.entries[query_idx]
    }
}

/// Reusable scratch vectors persisted on each [`super::lifecycle_ffi::KalpaDynamicSystem`],
/// one-shot runner, or observer replay context to eliminate steady-state heap churn.
#[derive(Default)]
pub(crate) struct WorkerScratch {
    sparse_gather: Vec<Vec<*mut u8>>,
    col_views: Vec<ColView>,
    matching_tables: Vec<(TableId, usize)>,
    matching_archetypes: Vec<(ArchetypeId, usize)>,
    arch_rows: Vec<TableRow>,
    rel_entities: Vec<EntityBits>,
    rel_added_ticks: Vec<Vec<u32>>,
    rel_changed_ticks: Vec<Vec<u32>>,
    rel_pre_changed_ticks: Vec<Vec<u32>>,
    query_cache: QueryMatchCache,
}

impl WorkerScratch {
    /// Invalidates cached archetype/table matches (e.g. after module reload or registry change).
    #[inline]
    pub(crate) fn clear_query_cache(&mut self) {
        self.query_cache.clear();
    }
}

// SAFETY: `WorkerScratch` is exclusively owned (`&mut`) whenever mutated; any raw pointers stored
// temporarily in `sparse_gather` / `col_views` during a chunk callback are never dereferenced
// across invocations (buffers are cleared before reuse).
unsafe impl Send for WorkerScratch {}
// SAFETY: No interior mutability; `&WorkerScratch` cannot be mutated concurrently.
unsafe impl Sync for WorkerScratch {}

impl SharedSysData<'_> {
    /// Runs `call` with a stack-resident [`WorkerSysCtx`] cast to `*mut SysCtx`, then drains and
    /// returns every non-empty [`OwnedCmdSlab`] recorded on the main thread and parallel workers.
    ///
    /// Using this scoped helper makes it impossible for a `*mut SysCtx` to outlive `SharedSysData`
    /// or to forget syncing/draining `worker_cmds` after a guest invocation.
    #[cfg(test)]
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(crate) fn exec_with_worker(self, call: impl FnOnce(*mut SysCtx)) -> Vec<OwnedCmdSlab> {
        let mut slabs = Vec::new();
        let mut slab = OwnedCmdSlab::empty();
        let mut scratch = WorkerScratch::default();
        self.exec_with_reused_worker(&mut slab, &mut scratch, &mut slabs, call);
        slabs
    }

    /// Runs `call` using caller-supplied pre-allocated [`OwnedCmdSlab`] and [`WorkerScratch`]
    /// buffers, recycling empty slabs in place without touching `out_slabs`.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(crate) fn exec_with_reused_worker(
        self,
        reusable_slab: &mut OwnedCmdSlab,
        scratch: &mut WorkerScratch,
        out_slabs: &mut Vec<OwnedCmdSlab>,
        call: impl FnOnce(*mut SysCtx),
    ) {
        let _ = self.exec_with_reused_worker_flags(reusable_slab, scratch, out_slabs, call);
    }

    /// Runs `call` using caller-supplied pre-allocated [`OwnedCmdSlab`] and [`WorkerScratch`]
    /// buffers and returns the guest-written [`kalpa_abi::SysCtxHeader::obs_flags`] bitmask.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(crate) fn exec_with_reused_worker_flags(
        self,
        reusable_slab: &mut OwnedCmdSlab,
        scratch: &mut WorkerScratch,
        out_slabs: &mut Vec<OwnedCmdSlab>,
        call: impl FnOnce(*mut SysCtx),
    ) -> u32 {
        let mut initial_slab = core::mem::take(reusable_slab);
        initial_slab.clear_keep_cap();
        let taken_scratch = core::mem::take(scratch);
        let mut worker = WorkerSysCtx::with_slab_and_scratch(
            self.clone_shared_ref(),
            initial_slab,
            taken_scratch,
        );
        let sys_ctx_ptr = ptr::from_mut(&mut worker).cast::<SysCtx>();
        call(sys_ctx_ptr);
        let obs_flags = worker.header.obs_flags;
        let (recycled_slab, returned_scratch) = worker.finish_recycle(out_slabs);
        *scratch = returned_scratch;
        if let Some(slab) = recycled_slab {
            *reusable_slab = slab;
        }
        let extra = self.worker_cmds.into_inner();
        if !extra.is_empty() {
            out_slabs.extend(extra);
        }
        obs_flags
    }
}

impl<'w> SharedSysData<'w> {
    #[inline]
    fn clone_shared_ref(&self) -> &Self {
        self
    }
}

/// Stack-resident per-worker execution context passed across the ABI as `*mut SysCtx`.
///
/// Each thread running guest callbacks owns its own `WorkerSysCtx` (avoiding lock contention on
/// `CmdBuf` writes and reusing scratch vectors for sparse gathers and `ColView` slices).
/// `header` MUST remain the first field (`#[repr(C)]`) so guest observers can toggle
/// `OBS_CTX_STOP_PROPAGATE` directly at offset `0` without an FFI trampoline.
#[repr(C)]
pub(crate) struct WorkerSysCtx<'a, 'w> {
    pub(crate) header: kalpa_abi::SysCtxHeader,
    pub(crate) shared: &'a SharedSysData<'w>,
    pub(crate) cmd_slab: OwnedCmdSlab,
    pub(crate) cmd_buf: CmdBuf,
    pub(crate) in_parallel_worker: bool,
    pub(crate) in_message_push: bool,
    scratch: WorkerScratch,
}

impl<'a, 'w> WorkerSysCtx<'a, 'w> {
    /// Creates a worker-local execution context bound to `shared` with an empty `CmdBuf` slab.
    #[inline]
    pub(crate) fn new(shared: &'a SharedSysData<'w>) -> Self {
        Self::with_slab_and_scratch(shared, OwnedCmdSlab::empty(), WorkerScratch::default())
    }

    /// Creates a worker-local execution context bound to `shared` reusing `cmd_slab` and `scratch`.
    #[inline]
    pub(crate) fn with_slab_and_scratch(
        shared: &'a SharedSysData<'w>,
        cmd_slab: OwnedCmdSlab,
        scratch: WorkerScratch,
    ) -> Self {
        let cmd_buf = cmd_slab.as_cmd_buf();
        Self {
            header: kalpa_abi::SysCtxHeader::default(),
            shared,
            cmd_slab,
            cmd_buf,
            in_parallel_worker: false,
            in_message_push: false,
            scratch,
        }
    }

    /// Clamps and copies a guest-updated `CmdBuf.cursor` back into the backing `OwnedCmdSlab`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn sync_cmd_cursor(&mut self, incoming: &CmdBuf) {
        self.cmd_slab.cursor = incoming.cursor.min(self.cmd_slab.cap);
        self.cmd_buf.cursor = self.cmd_slab.cursor;
    }

    /// Slot 6 (`cmd_flush_or_grow`) handler using raw pointers so `incoming == &raw mut (*raw_worker).cmd_buf`
    /// never forms co-existing `&mut WorkerSysCtx` and `&mut CmdBuf` aliases.
    ///
    /// # Safety
    /// - `raw_worker` MUST point to a live, properly aligned `WorkerSysCtx` owned by the calling worker.
    /// - `incoming` MUST be non-null and valid for reading and writing one `CmdBuf` (it may alias
    ///   `(*raw_worker).cmd_buf`).
    pub(crate) unsafe fn grow_cmd_buf_raw(
        raw_worker: *mut Self,
        incoming: *mut CmdBuf,
        min_bytes: usize,
    ) -> KalpaResult {
        // SAFETY: Caller guarantees `incoming` is valid for reading one `CmdBuf`.
        let incoming_val = unsafe { ptr::read(incoming) };
        // SAFETY: `cmd_slab` is a sibling field of `WorkerSysCtx` strictly disjoint from `cmd_buf`
        // (and from any external guest stack `CmdBuf`), so borrowing `&mut (*raw_worker).cmd_slab`
        // projects directly to the field without aliasing `incoming` or `(*raw_worker).cmd_buf`.
        let cmd_slab = unsafe { &mut (*raw_worker).cmd_slab };
        // SAFETY: Projecting a raw pointer to the `cmd_buf` field without forming `&mut`.
        let worker_cmd_buf_ptr = unsafe { &raw mut (*raw_worker).cmd_buf };

        if !incoming_val.ptr.is_null() && incoming_val.cap > 0 {
            cmd_slab.cursor = incoming_val.cursor.min(cmd_slab.cap);
        } else {
            // SAFETY: `worker_cmd_buf_ptr` points to the initialized `cmd_buf` field.
            let cur = unsafe { ptr::read(worker_cmd_buf_ptr).cursor };
            cmd_slab.cursor = cur.min(cmd_slab.cap);
        }
        if let Err(err) = cmd_slab.grow(min_bytes) {
            return err;
        }
        let new_buf = cmd_slab.as_cmd_buf();
        // SAFETY: Write through raw pointers so `incoming == worker_cmd_buf_ptr` never aliases `&mut`.
        unsafe {
            ptr::write(worker_cmd_buf_ptr, new_buf);
            if incoming != worker_cmd_buf_ptr {
                ptr::write(incoming, new_buf);
            }
        }
        KalpaResult::OK
    }

    /// Flushes any written command bytes from this worker into `out`.
    #[inline]
    pub(crate) fn finish_into(mut self, out: &mut Vec<OwnedCmdSlab>) {
        self.cmd_slab.cursor = self.cmd_buf.cursor.min(self.cmd_slab.cap);
        self.cmd_slab.issuer_mod_id = self.shared.issuer_mod_id;
        if self.cmd_slab.cursor > 0 {
            out.push(self.cmd_slab);
        }
    }

    /// Pushes this worker's slab into `out` if commands were written; otherwise returns the slab
    /// directly for immediate caller-side recycling alongside `self.scratch`.
    #[inline]
    pub(crate) fn finish_recycle(
        mut self,
        out: &mut Vec<OwnedCmdSlab>,
    ) -> (Option<OwnedCmdSlab>, WorkerScratch) {
        self.cmd_slab.cursor = self.cmd_buf.cursor.min(self.cmd_slab.cap);
        self.cmd_slab.issuer_mod_id = self.shared.issuer_mod_id;
        let recycled = if self.cmd_slab.cursor > 0 {
            out.push(self.cmd_slab);
            None
        } else {
            Some(self.cmd_slab)
        };
        (recycled, self.scratch)
    }
}

/// `Send + Sync` wrapper transporting a guest `ChunkCallbackFn` + `user_data` across
/// `ComputeTaskPool::scope` workers when `FOR_EACH_PAR` is set.
#[derive(Copy, Clone)]
struct SendChunkCb {
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
}

// SAFETY: Guests setting `FOR_EACH_PAR` contractually guarantee `cb` and `user_data` are safe to
// invoke concurrently from Bevy `ComputeTaskPool` worker threads.
unsafe impl Send for SendChunkCb {}
// SAFETY: Same `FOR_EACH_PAR` thread-safety contract as `Send`.
unsafe impl Sync for SendChunkCb {}

/// `Send + Sync` wrapper carrying an immutable base `*const EntityBits` pointer across parallel
/// intra-table worker tasks (each task reads a disjoint slice `[start..end)`).
#[derive(Copy, Clone)]
struct SendEntityPtr(*const EntityBits);

// SAFETY: `table.entities()` is read-only for the lifetime of `ComputeTaskPool::scope`.
unsafe impl Send for SendEntityPtr {}
// SAFETY: Same read-only guarantee as `Send`.
unsafe impl Sync for SendEntityPtr {}

/// `Send + Sync` borrowed slice of pre-resolved base `ColView`s for a single dense Bevy `Table`
/// so parallel intra-table tasks offset pointers on the stack with zero table/column lookups.
#[derive(Copy, Clone)]
struct SendColSlice<'a>(&'a [ColView]);

// SAFETY: Every parallel task deriving from `SendColSlice` accesses strictly disjoint row ranges
// `[start..end)` of each dense table column, and `FilteredAccessSet` guarantees disjointness from
// concurrent Bevy systems.
unsafe impl Send for SendColSlice<'_> {}
// SAFETY: Same disjoint-row guarantee as `Send`.
unsafe impl Sync for SendColSlice<'_> {}

/// Populates base `ColView` descriptors starting at `row0` of `table` into `stack_cols` (`<= 16`)
/// or `heap_cols` (`17..=63`) without allocating for common queries.
fn build_table_base_cols<'a>(
    table: &Table,
    len: usize,
    row0: TableRow,
    query: &CompiledQuery,
    stack_cols: &'a mut [MaybeUninit<ColView>; STACK_COL_CAP],
    heap_cols: &'a mut Vec<ColView>,
) -> &'a [ColView] {
    let data_count = query.data_term_indices.len();
    if data_count <= STACK_COL_CAP {
        for (i, &term_idx) in query.data_term_indices.iter().enumerate() {
            let term = &query.terms[term_idx];
            let view = match term.comp_id {
                None => empty_col_view(term),
                Some(comp_id) => build_dense_col_view_range(table, len, row0, term, comp_id),
            };
            stack_cols[i].write(view);
        }
        // SAFETY: Elements `0..data_count` were initialized immediately above.
        unsafe { core::slice::from_raw_parts(stack_cols.as_ptr().cast::<ColView>(), data_count) }
    } else {
        heap_cols.clear();
        heap_cols.reserve(data_count);
        for &term_idx in &query.data_term_indices {
            let term = &query.terms[term_idx];
            let view = match term.comp_id {
                None => empty_col_view(term),
                Some(comp_id) => build_dense_col_view_range(table, len, row0, term, comp_id),
            };
            heap_cols.push(view);
        }
        heap_cols.as_slice()
    }
}

/// Runs a single disjoint row slice `[start..start + chunk_len)` of a dense Bevy `Table` inside a
/// `FOR_EACH_PAR` worker task, offsetting pre-built `base_cols` on the stack with zero allocations.
#[allow(clippy::too_many_arguments)]
fn run_table_slice_par_worker(
    shared: &SharedSysData<'_>,
    base_cols: &[ColView],
    entities_base: *const EntityBits,
    start: usize,
    chunk_len: usize,
    send_cb: SendChunkCb,
    stop_flag: &AtomicBool,
    combined_dirty: &AtomicU64,
) {
    if stop_flag.load(Ordering::Relaxed) {
        return;
    }
    let mut local_worker = WorkerSysCtx::new(shared);
    local_worker.in_parallel_worker = true;

    let entities_ptr = if !entities_base.is_null() {
        // SAFETY: `start + chunk_len <= table.entity_count()` and `entities_base` is valid for
        // `table.entity_count()` `EntityBits` elements.
        unsafe { entities_base.add(start) }
    } else {
        ptr::null()
    };

    let offset_col = |col: &ColView| -> ColView {
        let data_ptr = if !col.ptr.is_null() && col.stride > 0 {
            // SAFETY: `start + chunk_len <= table_len` within the column's contiguous buffer.
            unsafe { col.ptr.add(start * col.stride as usize) }
        } else {
            col.ptr
        };
        let added_ticks = if !col.added_ticks.is_null() {
            // SAFETY: `start + chunk_len <= table_len` within the `added_ticks` slice.
            unsafe { col.added_ticks.add(start) }
        } else {
            ptr::null()
        };
        let changed_ticks = if !col.changed_ticks.is_null() {
            // SAFETY: `start + chunk_len <= table_len` within the `changed_ticks` slice; sibling
            // parallel tasks access strictly disjoint `[start..start + chunk_len)` ranges.
            unsafe { col.changed_ticks.add(start) }
        } else {
            ptr::null_mut()
        };
        ColView {
            ptr: data_ptr,
            added_ticks,
            changed_ticks,
            stride: col.stride,
            flags: col.flags,
        }
    };

    let mask = if base_cols.len() <= STACK_COL_CAP {
        let mut stack_cols = [MaybeUninit::<ColView>::uninit(); STACK_COL_CAP];
        for (i, col) in base_cols.iter().enumerate() {
            stack_cols[i].write(offset_col(col));
        }
        // SAFETY: Elements `0..base_cols.len()` were initialized immediately above.
        let cols_slice = unsafe {
            core::slice::from_raw_parts(stack_cols.as_ptr().cast::<ColView>(), base_cols.len())
        };
        invoke_chunk_cb(
            &mut local_worker,
            send_cb.cb,
            send_cb.user_data,
            entities_ptr,
            cols_slice,
            chunk_len,
            0,
        )
    } else {
        let cols_vec: Vec<ColView> = base_cols.iter().map(offset_col).collect();
        invoke_chunk_cb(
            &mut local_worker,
            send_cb.cb,
            send_cb.user_data,
            entities_ptr,
            &cols_vec,
            chunk_len,
            0,
        )
    };

    let dirty = mask & !CHUNK_STOP;
    if dirty != 0 {
        combined_dirty.fetch_or(dirty, Ordering::Relaxed);
    }
    if (mask & CHUNK_STOP) != 0 {
        stop_flag.store(true, Ordering::Relaxed);
    }
    if local_worker.cmd_slab.cursor > 0 {
        local_worker.finish_into(&mut shared.worker_cmds.lock());
    }
}

/// Partitions a single large dense `Table` across `pool` in 64-row-aligned disjoint chunks and
/// stamps `Column::get_summary_tick()` once per table after all workers complete.
fn push_single_table_par(
    worker: &mut WorkerSysCtx<'_, '_>,
    pool: &ComputeTaskPool,
    query: &CompiledQuery,
    table_id: TableId,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) {
    let shared = worker.shared;
    // SAFETY: Caller's `FilteredAccessSet` guarantees disjoint access to the queried columns.
    let storages = unsafe { shared.world_cell.storages() };
    let Some(table) = storages.tables.get(table_id) else {
        return;
    };
    let len = table.entity_count() as usize;
    if len == 0 || should_skip_by_summary_tick(table, query, shared.last_run, shared.this_run) {
        return;
    }

    let thread_count = pool.thread_num().max(1);
    let max_chunks = (len / MIN_PAR_CHUNK_ROWS).max(1);
    let num_chunks = thread_count.min(max_chunks);
    if num_chunks <= 1 {
        let _ = push_table_chunk(worker, query, table_id, cb, user_data);
        return;
    }

    let Ok(Some(loc0)) = shared.world_cell.entities().get(table.entities()[0]) else {
        return;
    };
    let mut stack_base = [MaybeUninit::<ColView>::uninit(); STACK_COL_CAP];
    let mut heap_base = core::mem::take(&mut worker.scratch.col_views);
    let base_cols = SendColSlice(build_table_base_cols(
        table,
        len,
        loc0.table_row,
        query,
        &mut stack_base,
        &mut heap_base,
    ));
    let entities_base = SendEntityPtr(if cfg!(target_endian = "little") {
        table.entities().as_ptr().cast::<EntityBits>()
    } else {
        ptr::null()
    });
    let stop_flag = AtomicBool::new(false);
    let combined_dirty = AtomicU64::new(0);
    let send_cb = SendChunkCb { cb, user_data };

    let total_blocks = len / PAR_CHUNK_ALIGN_ROWS;
    let base_blocks = total_blocks / num_chunks;
    let rem_blocks = total_blocks % num_chunks;

    pool.scope(|scope| {
        let stop_ref = &stop_flag;
        let dirty_ref = &combined_dirty;
        let mut cursor = 0usize;
        for chunk_idx in 0..num_chunks {
            let blocks = base_blocks + usize::from(chunk_idx < rem_blocks);
            let start = cursor;
            let end = if chunk_idx + 1 == num_chunks {
                len
            } else {
                start + blocks * PAR_CHUNK_ALIGN_ROWS
            };
            cursor = end;
            let chunk_len = end - start;
            if chunk_len == 0 {
                continue;
            }
            scope.spawn(async move {
                let cols_slice = base_cols;
                let entities_ptr = entities_base;
                run_table_slice_par_worker(
                    shared,
                    cols_slice.0,
                    entities_ptr.0,
                    start,
                    chunk_len,
                    send_cb,
                    stop_ref,
                    dirty_ref,
                );
            });
        }
    });

    worker.scratch.col_views = heap_base;

    stamp_dirty_summary_ticks(
        table,
        query,
        combined_dirty.load(Ordering::Relaxed),
        shared.this_run,
    );
}

/// Slot 2 `for_each_chunk` implementation supporting sequential, parallel, and message-queue push.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn for_each_chunk_impl(
    worker: &mut WorkerSysCtx<'_, '_>,
    query_idx: u32,
    flags: u32,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> KalpaResult {
    let shared = worker.shared;
    if shared.faulted.load(Ordering::Relaxed) {
        return KalpaResult::ERR_FAULT;
    }
    let Some(query) = shared.queries.get(query_idx as usize) else {
        return KalpaResult::ERR_INVALID_ARG;
    };

    // Inside a `FOR_EACH_PAR` worker thread, nested message-queue reads (which mutably borrow
    // `DynamicMessageQueues`) and nested writable ECS/relation queries would race across sibling
    // `ComputeTaskPool` workers. Reject them cleanly and keep nested read-only queries sequential.
    if worker.in_parallel_worker
        && ((query.kind & QUERY_KIND_MESSAGE) != 0
            || query.terms.iter().any(|t| (t.flags & COL_FLAG_WRITE) != 0))
    {
        return KalpaResult::ERR_INVALID_ARG;
    }

    if (query.kind & QUERY_KIND_MESSAGE) != 0 {
        return push_message_chunks(worker, query, cb, user_data);
    }
    if (query.kind & QUERY_KIND_RELATION_TARGET) != 0 {
        return push_relation_target_chunks(worker, query, cb, user_data);
    }
    // `ChunkCallbackFn` returns a 64-bit mask where bit 63 is `CHUNK_STOP`, leaving 63 column bits.
    if query.data_term_indices.len() > 63 {
        return KalpaResult::ERR_INVALID_ARG;
    }

    let has_sparse_term = query.terms.iter().any(|t| t.is_sparse);
    if has_sparse_term {
        let mut matching_archetypes = core::mem::take(&mut worker.scratch.matching_archetypes);
        collect_matching_archetypes(
            shared.world_cell,
            shared.queries,
            query_idx as usize,
            query,
            &mut worker.scratch.query_cache,
            &mut matching_archetypes,
        );
        if matching_archetypes.is_empty() {
            worker.scratch.matching_archetypes = matching_archetypes;
            return KalpaResult::OK;
        }

        let total_rows: usize = matching_archetypes.iter().map(|(_, n)| *n).sum();
        let pool = if cfg!(not(target_arch = "wasm32"))
            && !worker.in_parallel_worker
            && (flags & FOR_EACH_PAR) != 0
            && matching_archetypes.len() > 1
            && total_rows >= 64
        {
            ComputeTaskPool::try_get().filter(|p| p.thread_num() > 1)
        } else {
            None
        };

        let Some(pool) = pool else {
            for &(arch_id, _) in &matching_archetypes {
                if push_archetype_chunk(worker, query, arch_id, cb, user_data) {
                    break;
                }
            }
            worker.cmd_slab.cursor = worker.cmd_buf.cursor.min(worker.cmd_slab.cap);
            worker.scratch.matching_archetypes = matching_archetypes;
            return KalpaResult::OK;
        };

        let stop_flag = AtomicBool::new(false);
        let send_cb = SendChunkCb { cb, user_data };
        pool.scope(|scope| {
            for &(arch_id, _) in &matching_archetypes {
                let stop_ref = &stop_flag;
                scope.spawn(async move {
                    let send_cb = send_cb;
                    if stop_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut local_worker = WorkerSysCtx::new(shared);
                    local_worker.in_parallel_worker = true;
                    if push_archetype_chunk(
                        &mut local_worker,
                        query,
                        arch_id,
                        send_cb.cb,
                        send_cb.user_data,
                    ) {
                        stop_ref.store(true, Ordering::Relaxed);
                    }
                    if local_worker.cmd_slab.cursor > 0 {
                        local_worker.finish_into(&mut shared.worker_cmds.lock());
                    }
                });
            }
        });

        worker.scratch.matching_archetypes = matching_archetypes;
        return KalpaResult::OK;
    }

    let mut matching_tables = core::mem::take(&mut worker.scratch.matching_tables);
    collect_matching_tables(
        shared.world_cell,
        shared.queries,
        query_idx as usize,
        query,
        &mut worker.scratch.query_cache,
        &mut matching_tables,
    );
    if matching_tables.is_empty() {
        worker.scratch.matching_tables = matching_tables;
        return KalpaResult::OK;
    }

    let total_rows: usize = matching_tables.iter().map(|(_, n)| *n).sum();
    let pool = if cfg!(not(target_arch = "wasm32"))
        && !worker.in_parallel_worker
        && (flags & FOR_EACH_PAR) != 0
        && (total_rows >= SINGLE_TABLE_PAR_MIN_ROWS
            || (matching_tables.len() > 1 && total_rows >= 64))
    {
        ComputeTaskPool::try_get().filter(|p| p.thread_num() > 1)
    } else {
        None
    };

    let Some(pool) = pool else {
        for &(table_id, _) in &matching_tables {
            if push_table_chunk(worker, query, table_id, cb, user_data) {
                break;
            }
        }
        worker.cmd_slab.cursor = worker.cmd_buf.cursor.min(worker.cmd_slab.cap);
        worker.scratch.matching_tables = matching_tables;
        return KalpaResult::OK;
    };

    if matching_tables.len() == 1 {
        push_single_table_par(worker, pool, query, matching_tables[0].0, cb, user_data);
        worker.scratch.matching_tables = matching_tables;
        return KalpaResult::OK;
    }

    let stop_flag = AtomicBool::new(false);
    let send_cb = SendChunkCb { cb, user_data };
    pool.scope(|scope| {
        for &(table_id, _) in &matching_tables {
            let stop_ref = &stop_flag;
            scope.spawn(async move {
                let send_cb = send_cb;
                if stop_ref.load(Ordering::Relaxed) {
                    return;
                }
                let mut local_worker = WorkerSysCtx::new(shared);
                local_worker.in_parallel_worker = true;
                if push_table_chunk(
                    &mut local_worker,
                    query,
                    table_id,
                    send_cb.cb,
                    send_cb.user_data,
                ) {
                    stop_ref.store(true, Ordering::Relaxed);
                }
                if local_worker.cmd_slab.cursor > 0 {
                    local_worker.finish_into(&mut shared.worker_cmds.lock());
                }
            });
        }
    });

    worker.scratch.matching_tables = matching_tables;
    KalpaResult::OK
}

/// Collects non-empty Bevy `ArchetypeId`s matching `query`'s required/without filters using the
/// incremental [`QueryMatchCache`] so steady-state frames avoid scanning all world archetypes.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn collect_matching_archetypes(
    world_cell: UnsafeWorldCell<'_>,
    queries: &[CompiledQuery],
    query_idx: usize,
    query: &CompiledQuery,
    cache: &mut QueryMatchCache,
    matching_archetypes: &mut Vec<(ArchetypeId, usize)>,
) {
    matching_archetypes.clear();
    let archetypes = world_cell.archetypes();
    let cur_len = archetypes.len();
    let entry = cache.entry_mut(world_cell.id(), queries, query_idx);
    if entry.arch_len != cur_len {
        if cur_len < entry.arch_len {
            entry.archetypes.clear();
            entry.arch_len = 0;
        }
        for arch in archetypes.iter().skip(entry.arch_len) {
            if archetype_matches(arch, query) {
                entry.archetypes.push(arch.id());
            }
        }
        entry.arch_len = cur_len;
    }
    for &aid in &entry.archetypes {
        if let Some(arch) = archetypes.get(aid) {
            let len = arch.entities().len();
            if len > 0 {
                matching_archetypes.push((aid, len));
            }
        }
    }
}

/// Collects unique non-empty Bevy `TableId`s matching `query`'s required/without filters using the
/// incremental [`QueryMatchCache`] so steady-state frames avoid scanning all world archetypes.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn collect_matching_tables(
    world_cell: UnsafeWorldCell<'_>,
    queries: &[CompiledQuery],
    query_idx: usize,
    query: &CompiledQuery,
    cache: &mut QueryMatchCache,
    matching_tables: &mut Vec<(TableId, usize)>,
) {
    matching_tables.clear();
    let archetypes = world_cell.archetypes();
    let cur_len = archetypes.len();
    let entry = cache.entry_mut(world_cell.id(), queries, query_idx);
    if entry.arch_len != cur_len {
        if cur_len < entry.arch_len {
            entry.tables.clear();
            entry.arch_len = 0;
        }
        for arch in archetypes.iter().skip(entry.arch_len) {
            if archetype_matches(arch, query) {
                let tid = arch.table_id();
                if !entry.tables.contains(&tid) {
                    entry.tables.push(tid);
                }
            }
        }
        entry.arch_len = cur_len;
    }
    // SAFETY: Read-only lookup of table row counts (`Table::entity_count`); `FilteredAccessSet`
    // guarantees no concurrent structural table mutations during system execution.
    let storages = unsafe { world_cell.storages() };
    for &tid in &entry.tables {
        if let Some(table) = storages.tables.get(tid) {
            let len = table.entity_count() as usize;
            if len > 0 {
                matching_tables.push((tid, len));
            }
        }
    }
}

/// Pushes unread message halves `(buf_a, buf_b)` for `QUERY_KIND_MESSAGE` and updates the
/// persistent `(mod_name, sys_name, msg_schema_hash)` reader cursor.
///
/// Guards against re-entrant `QUERY_KIND_MESSAGE` dispatch on the same worker (which would
/// otherwise form a second live `&mut DynamicMessageQueues` aliasing the outer borrow).
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn push_message_chunks(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> KalpaResult {
    if worker.in_message_push {
        return KalpaResult::ERR_INVALID_ARG;
    }
    worker.in_message_push = true;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        push_message_chunks_inner(worker, query, cb, user_data)
    }));
    worker.in_message_push = false;
    match res {
        Ok(rc) => rc,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Inner body of [`push_message_chunks`] executed with `worker.in_message_push == true`.
fn push_message_chunks_inner(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> KalpaResult {
    let Some(term) = query.terms.first() else {
        return KalpaResult::ERR_INVALID_ARG;
    };
    let shared = worker.shared;
    // SAFETY: Systems declaring `QUERY_KIND_MESSAGE` register write access to `DynamicMessageQueues`
    // in `FilteredAccessSet`, observers/one-shots execute with exclusive `&mut World` access,
    // `worker.in_parallel_worker` is false, and `worker.in_message_push` prevents re-entrant aliasing.
    let Some(mut queues) =
        (unsafe { shared.world_cell.get_resource_mut::<DynamicMessageQueues>() })
    else {
        return KalpaResult::ERR_NOT_FOUND;
    };

    let cursor = queues.cursor_for(shared.mod_name, shared.sys_name, query.schema_hash);
    let Some(ch) = queues.channel_mut(term.handle) else {
        return KalpaResult::OK;
    };

    let elem_size = ch.elem_size;
    let dangling = NonNull::<u8>::dangling().as_ptr();
    let halves: [(*mut u8, usize); 2] = match NonZeroUsize::new(elem_size) {
        None => {
            let (a_cnt, b_cnt, _) = ch.unread_zst_counts(cursor);
            [(dangling, a_cnt), (dangling, b_cnt)]
        }
        Some(nz) => {
            let (sa, sb, _) = ch.unread_slices(cursor);
            let a_cnt = sa.len() / nz.get();
            let b_cnt = sb.len() / nz.get();
            [
                (if a_cnt > 0 { sa.as_mut_ptr() } else { dangling }, a_cnt),
                (if b_cnt > 0 { sb.as_mut_ptr() } else { dangling }, b_cnt),
            ]
        }
    };

    let mut consumed = cursor;
    for (ptr, len) in halves {
        if len == 0 {
            continue;
        }
        let col = ColView {
            ptr,
            added_ticks: ptr::null(),
            changed_ticks: ptr::null_mut(),
            stride: elem_size as u32,
            flags: term.flags,
        };
        let mask = invoke_chunk_cb(
            worker,
            cb,
            user_data,
            ptr::null(),
            &[col],
            len,
            QUERY_KIND_MESSAGE,
        );
        consumed = consumed.saturating_add(len);
        if (mask & CHUNK_STOP) != 0 {
            break;
        }
    }

    queues.set_cursor_for(
        shared.mod_name,
        shared.sys_name,
        query.schema_hash,
        consumed,
    );
    KalpaResult::OK
}

/// Evaluates whether candidate `entity` satisfies `terms[1..]` (`With`, `Without`, required
/// components, `Changed`, and `Added`) for `QUERY_KIND_RELATION_TARGET`.
fn relation_source_matches(
    world_cell: UnsafeWorldCell<'_>,
    entity: Entity,
    terms: &[CompiledQueryTerm],
    last_run: Tick,
    this_run: Tick,
) -> bool {
    let Ok(ec) = world_cell.get_entity(entity) else {
        return false;
    };
    let arch = ec.archetype();
    for term in terms {
        let Some(cid) = term.comp_id else {
            return false;
        };
        if (term.flags & TERM_FILTER_WITHOUT) != 0 {
            if arch.contains(cid) {
                return false;
            }
        } else if (term.flags & COL_FLAG_OPTIONAL) == 0 {
            if !arch.contains(cid) {
                return false;
            }
            if (term.flags & (TERM_FILTER_CHANGED | TERM_FILTER_ADDED)) != 0 {
                // SAFETY: `ec` is live and `cid` was verified in `arch` (read access declared in `FilteredAccessSet`).
                let Some(ticks) = (unsafe { ec.get_change_ticks_by_id(cid) }) else {
                    return false;
                };
                if (term.flags & TERM_FILTER_CHANGED) != 0
                    && !ticks.changed.is_newer_than(last_run, this_run)
                {
                    return false;
                }
                if (term.flags & TERM_FILTER_ADDED) != 0
                    && !ticks.added.is_newer_than(last_run, this_run)
                {
                    return false;
                }
            }
        }
    }
    true
}

/// Pushes sparse-gathered source entities targeting `RelationTargetQueryEnv::target_entity`
/// along `terms[0]` (`ChildOf` -> Bevy `Children`, or custom `Relation` -> `RelationEdges` reverse index).
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn push_relation_target_chunks(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> KalpaResult {
    if query.data_term_indices.len() > 63 {
        return KalpaResult::ERR_INVALID_ARG;
    }
    if user_data.is_null() {
        return KalpaResult::ERR_NULL_PTR;
    }
    let Some(rel_term) = query.terms.first() else {
        return KalpaResult::ERR_INVALID_ARG;
    };

    // SAFETY: `QUERY_KIND_RELATION_TARGET` guarantees `user_data` points to `RelationTargetQueryEnv`.
    let env = unsafe { ptr::read_unaligned(user_data.cast::<RelationTargetQueryEnv>()) };
    let Some(target_entity) = Entity::try_from_bits(env.target_entity.0) else {
        return KalpaResult::OK;
    };

    let shared = worker.shared;
    if shared.world_cell.get_entity(target_entity).is_err() {
        return KalpaResult::OK;
    }

    let child_of_cid = shared
        .world_cell
        .components()
        .get_valid_id(core::any::TypeId::of::<ChildOf>());
    let is_child_of = child_of_cid.is_some() && rel_term.comp_id == child_of_cid;
    let filter_terms = query.terms.get(1..).unwrap_or(&[]);

    worker.scratch.rel_entities.clear();
    if is_child_of {
        if let Ok(target_cell) = shared.world_cell.get_entity(target_entity) {
            // SAFETY: `KalpaDynamicSystem::initialize` declared shared read access on `Children`.
            if let Some(children) = unsafe { target_cell.get::<Children>() } {
                for &child in children.iter() {
                    if relation_source_matches(
                        shared.world_cell,
                        child,
                        filter_terms,
                        shared.last_run,
                        shared.this_run,
                    ) {
                        worker
                            .scratch
                            .rel_entities
                            .push(EntityBits(child.to_bits()));
                    }
                }
            }
        }
    } else {
        // SAFETY: `KalpaDynamicSystem::initialize` declared shared read access on `RelationEdges`.
        if let Some(edges) = unsafe { shared.world_cell.get_resource::<RelationEdges>() } {
            for &src_bits in edges.sources_for_target(rel_term.handle, env.target_entity) {
                if let Some(src_ent) = Entity::try_from_bits(src_bits.0)
                    && relation_source_matches(
                        shared.world_cell,
                        src_ent,
                        filter_terms,
                        shared.last_run,
                        shared.this_run,
                    )
                {
                    worker.scratch.rel_entities.push(src_bits);
                }
            }
        }
    }

    if worker.scratch.rel_entities.is_empty() {
        return KalpaResult::OK;
    }

    let data_count = query.data_term_indices.len();
    if worker.scratch.sparse_gather.len() < data_count {
        worker
            .scratch
            .sparse_gather
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_added_ticks.len() < data_count {
        worker
            .scratch
            .rel_added_ticks
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_changed_ticks.len() < data_count {
        worker
            .scratch
            .rel_changed_ticks
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_pre_changed_ticks.len() < data_count {
        worker
            .scratch
            .rel_pre_changed_ticks
            .resize_with(data_count, Vec::new);
    }

    worker.scratch.col_views.clear();
    let row_count = worker.scratch.rel_entities.len();
    let this_run_raw = shared.this_run.get();
    let changed_sentinel = this_run_raw.wrapping_sub(1);

    for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
        let term = &query.terms[term_idx];
        let gather = &mut worker.scratch.sparse_gather[col_idx];
        let added_buf = &mut worker.scratch.rel_added_ticks[col_idx];
        let changed_buf = &mut worker.scratch.rel_changed_ticks[col_idx];
        let pre_changed_buf = &mut worker.scratch.rel_pre_changed_ticks[col_idx];
        gather.clear();
        gather.reserve(row_count);
        added_buf.clear();
        changed_buf.clear();
        pre_changed_buf.clear();

        let need_added = (term.flags & TERM_FILTER_ADDED) != 0;
        let need_read_changed = (term.flags & TERM_FILTER_CHANGED) != 0;
        let is_write = (term.flags & COL_FLAG_WRITE) != 0;
        let need_changed = is_write || need_read_changed;
        if need_added {
            added_buf.reserve(row_count);
        }
        if need_changed {
            changed_buf.reserve(row_count);
        }
        if need_read_changed && is_write {
            pre_changed_buf.reserve(row_count);
        }

        let mut any_present = false;
        for &src_bits in &worker.scratch.rel_entities {
            let src_cell = Entity::try_from_bits(src_bits.0)
                .and_then(|e| shared.world_cell.get_entity(e).ok());
            match (src_cell, term.comp_id) {
                (Some(ec), Some(cid)) => {
                    if is_write {
                        // SAFETY: `KalpaDynamicSystem::initialize` declared write access on `cid`.
                        if let Ok(mut mut_untyped) = unsafe { ec.get_mut_by_id(cid) } {
                            gather.push(mut_untyped.bypass_change_detection().as_ptr());
                            any_present = true;
                        } else {
                            gather.push(ptr::null_mut());
                        }
                    } else {
                        // SAFETY: `KalpaDynamicSystem::initialize` declared read access on `cid`.
                        if let Some(ptr) = unsafe { ec.get_by_id(cid) } {
                            gather.push(ptr.as_ptr().cast_mut());
                            any_present = true;
                        } else {
                            gather.push(ptr::null_mut());
                        }
                    }
                    if need_added || need_read_changed {
                        // SAFETY: `cid` was declared in `FilteredAccessSet`.
                        let ticks = unsafe { ec.get_change_ticks_by_id(cid) };
                        if need_added {
                            added_buf.push(ticks.map_or(0, |t| t.added.get()));
                        }
                        if need_read_changed {
                            let ct = ticks.map_or(0, |t| t.changed.get());
                            changed_buf.push(ct);
                            if is_write {
                                pre_changed_buf.push(ct);
                            }
                        } else if is_write {
                            changed_buf.push(changed_sentinel);
                        }
                    } else if is_write {
                        changed_buf.push(changed_sentinel);
                    }
                }
                _ => {
                    gather.push(ptr::null_mut());
                    if need_added {
                        added_buf.push(0);
                    }
                    if need_changed {
                        changed_buf.push(if need_read_changed {
                            0
                        } else {
                            changed_sentinel
                        });
                        if need_read_changed && is_write {
                            pre_changed_buf.push(0);
                        }
                    }
                }
            }
        }

        if !any_present && (term.flags & COL_FLAG_OPTIONAL) != 0 {
            worker.scratch.col_views.push(empty_col_view(term));
        } else {
            worker.scratch.col_views.push(ColView {
                ptr: gather.as_mut_ptr().cast::<u8>(),
                added_ticks: if need_added {
                    added_buf.as_ptr()
                } else {
                    ptr::null()
                },
                changed_ticks: if need_changed {
                    changed_buf.as_mut_ptr()
                } else {
                    ptr::null_mut()
                },
                stride: term.stride,
                flags: term.flags | COL_FLAG_SPARSE,
            });
        }
    }

    // Move ALL scratch buffers referenced by `ColView` or post-call tick stamping into stack locals
    // so nested `for_each_chunk` calls from inside `cb` can never reallocate or clobber them.
    let cols = core::mem::take(&mut worker.scratch.col_views);
    let rel_entities = core::mem::take(&mut worker.scratch.rel_entities);
    let sparse_gather = core::mem::take(&mut worker.scratch.sparse_gather);
    let rel_added_ticks = core::mem::take(&mut worker.scratch.rel_added_ticks);
    let rel_changed_ticks = core::mem::take(&mut worker.scratch.rel_changed_ticks);
    let rel_pre_changed_ticks = core::mem::take(&mut worker.scratch.rel_pre_changed_ticks);

    let mask = invoke_chunk_cb(
        worker,
        cb,
        env.inner_user_data,
        rel_entities.as_ptr(),
        &cols,
        row_count,
        QUERY_KIND_RELATION_TARGET,
    );

    let dirty_mask = mask & !CHUNK_STOP;
    if dirty_mask != 0 {
        // SAFETY: Read-only lookup into table column metadata (`AtomicTick`) for `summary_tick`.
        let storages = unsafe { shared.world_cell.storages() };
        for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
            if (dirty_mask & (1u64 << col_idx)) == 0 {
                continue;
            }
            let term = &query.terms[term_idx];
            if (term.flags & COL_FLAG_WRITE) == 0 || (term.flags & COL_FLAG_UNTRACKED) != 0 {
                continue;
            }
            let Some(cid) = term.comp_id else {
                continue;
            };
            let need_read_changed = (term.flags & TERM_FILTER_CHANGED) != 0;
            let changed_buf = &rel_changed_ticks[col_idx];
            let pre_buf = &rel_pre_changed_ticks[col_idx];
            let mut any_row_tick_written = false;
            for (row, &src_bits) in rel_entities.iter().enumerate() {
                let post = changed_buf.get(row).copied();
                let wrote_this_row = if need_read_changed {
                    post == Some(this_run_raw) && pre_buf.get(row).copied() != Some(this_run_raw)
                } else {
                    post == Some(this_run_raw)
                };
                if wrote_this_row {
                    any_row_tick_written = true;
                    stamp_entity_and_summary_tick(
                        shared.world_cell,
                        storages,
                        src_bits,
                        cid,
                        term.is_sparse,
                        shared.this_run,
                    );
                }
            }
            if !any_row_tick_written {
                for &src_bits in &rel_entities {
                    stamp_entity_and_summary_tick(
                        shared.world_cell,
                        storages,
                        src_bits,
                        cid,
                        term.is_sparse,
                        shared.this_run,
                    );
                }
            }
        }
    }

    worker.scratch.col_views = cols;
    worker.scratch.rel_entities = rel_entities;
    worker.scratch.sparse_gather = sparse_gather;
    worker.scratch.rel_added_ticks = rel_added_ticks;
    worker.scratch.rel_changed_ticks = rel_changed_ticks;
    worker.scratch.rel_pre_changed_ticks = rel_pre_changed_ticks;

    KalpaResult::OK
}

/// Stamps an entity's component `changed_tick` and its dense table column `summary_tick`.
fn stamp_entity_and_summary_tick(
    world_cell: UnsafeWorldCell<'_>,
    storages: &Storages,
    entity_bits: EntityBits,
    comp_id: ComponentId,
    is_sparse: bool,
    this_run: Tick,
) {
    let Some(e) = Entity::try_from_bits(entity_bits.0) else {
        return;
    };
    let Ok(ec) = world_cell.get_entity(e) else {
        return;
    };
    let loc = ec.location();
    // SAFETY: Caller declared write access on `comp_id` in `FilteredAccessSet`.
    if let Ok(mut mut_untyped) = unsafe { ec.get_mut_by_id(comp_id) } {
        mut_untyped.set_changed();
    }
    if !is_sparse
        && let Some(table) = storages.tables.get(loc.table_id)
        && let Some(col) = table.get_column(comp_id)
        && let Some(summary) = col.get_summary_tick()
    {
        summary.set(this_run);
    }
}

/// Returns `true` if `arch` satisfies every required and `without` term in `query`.
fn archetype_matches(arch: &Archetype, query: &CompiledQuery) -> bool {
    for term in &query.terms {
        let Some(comp_id) = term.comp_id else {
            return false;
        };
        if (term.flags & TERM_FILTER_WITHOUT) != 0 {
            if arch.contains(comp_id) {
                return false;
            }
        } else if (term.flags & COL_FLAG_OPTIONAL) == 0 && !arch.contains(comp_id) {
            return false;
        }
    }
    true
}

/// Returns `true` when any `Changed<T>` dense term on `table` has an older `summary_tick` than
/// `(last_run, this_run)`, letting `push_table_chunk` skip untouched archetypes in O(1).
fn should_skip_by_summary_tick(
    table: &Table,
    query: &CompiledQuery,
    last_run: Tick,
    this_run: Tick,
) -> bool {
    query.data_term_indices.iter().any(|&term_idx| {
        let term = &query.terms[term_idx];
        (term.flags & TERM_FILTER_CHANGED) != 0
            && (term.flags & COL_FLAG_UNTRACKED) == 0
            && !term.is_sparse
            && term
                .comp_id
                .and_then(|cid| table.get_column(cid))
                .and_then(|col| col.get_summary_tick())
                .is_some_and(|summary| !summary.get().is_newer_than(last_run, this_run))
    })
}

/// Gathers per-entity pointers and Bevy change ticks for a `@sparse` component into reusable
/// `WorkerSysCtx` buffers and returns a `ColView` tagged with `COL_FLAG_SPARSE`.
#[allow(clippy::too_many_arguments)]
fn build_sparse_col_view_with_ticks(
    storages: &Storages,
    entities: &[Entity],
    term: &CompiledQueryTerm,
    comp_id: ComponentId,
    this_run_raw: u32,
    gather: &mut Vec<*mut u8>,
    added_buf: &mut Vec<u32>,
    changed_buf: &mut Vec<u32>,
    pre_changed_buf: &mut Vec<u32>,
) -> ColView {
    let Some(sparse_set) = storages.sparse_sets.get(comp_id) else {
        return empty_col_view(term);
    };
    let row_count = entities.len();
    let need_added = (term.flags & TERM_FILTER_ADDED) != 0;
    let need_read_changed = (term.flags & TERM_FILTER_CHANGED) != 0;
    let is_write = (term.flags & COL_FLAG_WRITE) != 0;
    let need_changed = is_write || need_read_changed;
    let sentinel = this_run_raw.wrapping_sub(1);

    gather.clear();
    gather.reserve(row_count);
    added_buf.clear();
    changed_buf.clear();
    pre_changed_buf.clear();
    if need_added {
        added_buf.reserve(row_count);
    }
    if need_changed {
        changed_buf.reserve(row_count);
    }
    if need_read_changed && is_write {
        pre_changed_buf.reserve(row_count);
    }

    let mut any_present = false;
    for &entity in entities {
        if let Some((ptr, ticks)) = sparse_set.get_with_ticks(entity) {
            gather.push(ptr.as_ptr().cast_mut());
            any_present = true;
            if need_added {
                // SAFETY: `comp_id` read/write access was declared in `FilteredAccessSet`.
                added_buf.push(unsafe { (*ticks.added.get()).get() });
            }
            if need_read_changed {
                // SAFETY: `comp_id` read/write access was declared in `FilteredAccessSet`.
                let ct = unsafe { (*ticks.changed.get()).get() };
                changed_buf.push(ct);
                if is_write {
                    pre_changed_buf.push(ct);
                }
            } else if is_write {
                changed_buf.push(sentinel);
            }
        } else {
            gather.push(ptr::null_mut());
            if need_added {
                added_buf.push(0);
            }
            if need_changed {
                changed_buf.push(if need_read_changed { 0 } else { sentinel });
                if need_read_changed && is_write {
                    pre_changed_buf.push(0);
                }
            }
        }
    }
    if !any_present && (term.flags & COL_FLAG_OPTIONAL) != 0 {
        return empty_col_view(term);
    }
    ColView {
        ptr: gather.as_mut_ptr().cast::<u8>(),
        added_ticks: if need_added {
            added_buf.as_ptr()
        } else {
            ptr::null()
        },
        changed_ticks: if need_changed {
            changed_buf.as_mut_ptr()
        } else {
            ptr::null_mut()
        },
        stride: term.stride,
        flags: term.flags | COL_FLAG_SPARSE,
    }
}

/// Builds a contiguous SoA [`ColView`] for rows `start_row..start_row + run_len` of a dense table
/// column, exposing `added_ticks` and `changed_ticks` only when requested by `term.flags`.
fn build_dense_col_view_range(
    table: &Table,
    table_len: usize,
    start_row: TableRow,
    term: &CompiledQueryTerm,
    comp_id: ComponentId,
) -> ColView {
    let Some(col) = table.get_column(comp_id) else {
        return empty_col_view(term);
    };
    let row_offset = start_row.index();
    // SAFETY: `start_row.index() < table_len == table.entity_count()`.
    let data_ptr = unsafe { col.get_data_unchecked(start_row) }
        .as_ptr()
        .cast_mut();
    let added_ticks = if (term.flags & TERM_FILTER_ADDED) != 0 {
        // SAFETY: `table_len == table.entity_count()`, `row_offset < table_len`, and
        // `UnsafeCell<Tick>` is a 4B-aligned `u32`.
        unsafe {
            col.get_added_ticks_slice(table_len)
                .as_ptr()
                .add(row_offset)
        }
        .cast::<u32>()
    } else {
        ptr::null()
    };
    let changed_ticks = if (term.flags & (COL_FLAG_WRITE | TERM_FILTER_CHANGED)) != 0 {
        // SAFETY: `table_len == table.entity_count()`, `row_offset < table_len`, and
        // `UnsafeCell<Tick>` is a 4B-aligned interior-mutable `u32`.
        unsafe {
            col.get_changed_ticks_slice(table_len)
                .as_ptr()
                .add(row_offset)
        }
        .cast::<u32>()
        .cast_mut()
    } else {
        ptr::null_mut()
    };
    ColView {
        ptr: data_ptr,
        added_ticks,
        changed_ticks,
        stride: term.stride,
        flags: term.flags,
    }
}

/// Pushes one contiguous `TableRow` run of `table` belonging strictly to a single matching
/// archetype, propagating sparse ticks and preserving scratch buffers across nested calls.
#[allow(clippy::too_many_arguments)]
fn push_archetype_table_run(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    storages: &Storages,
    table: &Table,
    table_len: usize,
    start_row: TableRow,
    run_len: usize,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> bool {
    let shared = worker.shared;
    let row_start = start_row.index();
    let run_entities = &table.entities()[row_start..row_start + run_len];
    let data_count = query.data_term_indices.len();
    if worker.scratch.sparse_gather.len() < data_count {
        worker
            .scratch
            .sparse_gather
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_added_ticks.len() < data_count {
        worker
            .scratch
            .rel_added_ticks
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_changed_ticks.len() < data_count {
        worker
            .scratch
            .rel_changed_ticks
            .resize_with(data_count, Vec::new);
    }
    if worker.scratch.rel_pre_changed_ticks.len() < data_count {
        worker
            .scratch
            .rel_pre_changed_ticks
            .resize_with(data_count, Vec::new);
    }

    worker.scratch.col_views.clear();
    let this_run_raw = shared.this_run.get();

    for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
        let term = &query.terms[term_idx];
        let view = match term.comp_id {
            None => empty_col_view(term),
            Some(comp_id) if term.is_sparse => build_sparse_col_view_with_ticks(
                storages,
                run_entities,
                term,
                comp_id,
                this_run_raw,
                &mut worker.scratch.sparse_gather[col_idx],
                &mut worker.scratch.rel_added_ticks[col_idx],
                &mut worker.scratch.rel_changed_ticks[col_idx],
                &mut worker.scratch.rel_pre_changed_ticks[col_idx],
            ),
            Some(comp_id) => build_dense_col_view_range(table, table_len, start_row, term, comp_id),
        };
        worker.scratch.col_views.push(view);
    }

    // Move ALL scratch buffers referenced by `ColView` or post-call tick stamping into stack locals
    // so nested `for_each_chunk` calls from inside `cb` can never reallocate or clobber them.
    let cols = core::mem::take(&mut worker.scratch.col_views);
    let sparse_gather = core::mem::take(&mut worker.scratch.sparse_gather);
    let rel_added_ticks = core::mem::take(&mut worker.scratch.rel_added_ticks);
    let rel_changed_ticks = core::mem::take(&mut worker.scratch.rel_changed_ticks);
    let rel_pre_changed_ticks = core::mem::take(&mut worker.scratch.rel_pre_changed_ticks);

    let entities_ptr = if cfg!(target_endian = "little") {
        run_entities.as_ptr().cast::<EntityBits>()
    } else {
        ptr::null()
    };
    let mask = invoke_chunk_cb(worker, cb, user_data, entities_ptr, &cols, run_len, 0);

    let dirty_mask = mask & !CHUNK_STOP;
    stamp_dirty_summary_ticks(table, query, dirty_mask, shared.this_run);

    // Propagate dirty `changed_ticks` back into Bevy's `ComponentSparseSet` for written `@sparse` columns.
    if dirty_mask != 0 {
        for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
            if (dirty_mask & (1u64 << col_idx)) == 0 {
                continue;
            }
            let term = &query.terms[term_idx];
            if !term.is_sparse
                || (term.flags & COL_FLAG_WRITE) == 0
                || (term.flags & COL_FLAG_UNTRACKED) != 0
            {
                continue;
            }
            let Some(cid) = term.comp_id else {
                continue;
            };
            let Some(sparse_set) = storages.sparse_sets.get(cid) else {
                continue;
            };
            let need_read_changed = (term.flags & TERM_FILTER_CHANGED) != 0;
            let changed_buf = &rel_changed_ticks[col_idx];
            let pre_buf = &rel_pre_changed_ticks[col_idx];
            let mut any_row_tick_written = false;
            for (row, &entity) in run_entities.iter().enumerate() {
                let post = changed_buf.get(row).copied();
                let wrote_this_row = if need_read_changed {
                    post == Some(this_run_raw) && pre_buf.get(row).copied() != Some(this_run_raw)
                } else {
                    post == Some(this_run_raw)
                };
                if wrote_this_row {
                    any_row_tick_written = true;
                    if let Some(cell) = sparse_set.get_changed_tick(entity) {
                        // SAFETY: Query declared write access on `cid` in `FilteredAccessSet` and
                        // parallel archetype workers touch disjoint entities.
                        unsafe { *cell.get() = shared.this_run };
                    }
                }
            }
            if !any_row_tick_written {
                for &entity in run_entities {
                    if let Some(cell) = sparse_set.get_changed_tick(entity) {
                        // SAFETY: Query declared write access on `cid` in `FilteredAccessSet` and
                        // parallel archetype workers touch disjoint entities.
                        unsafe { *cell.get() = shared.this_run };
                    }
                }
            }
        }
    }

    worker.scratch.col_views = cols;
    worker.scratch.sparse_gather = sparse_gather;
    worker.scratch.rel_added_ticks = rel_added_ticks;
    worker.scratch.rel_changed_ticks = rel_changed_ticks;
    worker.scratch.rel_pre_changed_ticks = rel_pre_changed_ticks;

    (mask & CHUNK_STOP) != 0
}

/// Pushes only the entities belonging to `arch_id` (preserving archetype boundaries inside shared
/// tables for `@sparse` components and sparse `With`/`Without` filters) in maximal contiguous
/// `TableRow` runs so dense columns remain zero-copy contiguous `ColView` slices.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn push_archetype_chunk(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    arch_id: ArchetypeId,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> bool {
    let shared = worker.shared;
    let Some(arch) = shared.world_cell.archetypes().get(arch_id) else {
        return false;
    };
    let arch_len = arch.entities().len();
    if arch_len == 0 {
        return false;
    }
    // SAFETY: Caller's `FilteredAccessSet` guarantees disjoint access to the queried columns.
    let storages = unsafe { shared.world_cell.storages() };
    let Some(table) = storages.tables.get(arch.table_id()) else {
        return false;
    };
    let table_len = table.entity_count() as usize;
    if table_len == 0 || should_skip_by_summary_tick(table, query, shared.last_run, shared.this_run)
    {
        return false;
    }

    // Fast path: this archetype is the sole occupant of its table, so rows `0..table_len` are one run.
    if arch_len == table_len {
        let Ok(Some(loc0)) = shared.world_cell.entities().get(table.entities()[0]) else {
            return false;
        };
        return push_archetype_table_run(
            worker,
            query,
            storages,
            table,
            table_len,
            loc0.table_row,
            table_len,
            cb,
            user_data,
        );
    }

    // Multiple archetypes share `table`: collect this archetype's exact `TableRow`s, sort them,
    // and dispatch one contiguous sub-slice chunk per maximal contiguous run.
    let mut arch_rows = core::mem::take(&mut worker.scratch.arch_rows);
    arch_rows.clear();
    arch_rows.reserve(arch_len);
    for ae in arch.entities() {
        arch_rows.push(ae.table_row());
    }
    arch_rows.sort_unstable_by_key(|r| r.index());

    let mut stopped = false;
    let mut i = 0;
    while i < arch_rows.len() {
        let start_row = arch_rows[i];
        let mut run_len = 1usize;
        while i + run_len < arch_rows.len()
            && arch_rows[i + run_len].index() == start_row.index() + run_len
        {
            run_len += 1;
        }
        if push_archetype_table_run(
            worker, query, storages, table, table_len, start_row, run_len, cb, user_data,
        ) {
            stopped = true;
            break;
        }
        i += run_len;
    }

    worker.scratch.arch_rows = arch_rows;
    stopped
}

/// Assembles `ColView`s for dense-only `table_id`, invokes `cb`, stamps `summary_tick`s from the
/// returned dirty bitmask, and returns `true` if `CHUNK_STOP` was requested.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn push_table_chunk(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    table_id: TableId,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> bool {
    let shared = worker.shared;
    // SAFETY: Caller's `FilteredAccessSet` guarantees disjoint access to the queried columns.
    let storages = unsafe { shared.world_cell.storages() };
    let Some(table) = storages.tables.get(table_id) else {
        return false;
    };
    let len = table.entity_count() as usize;
    if len == 0 || should_skip_by_summary_tick(table, query, shared.last_run, shared.this_run) {
        return false;
    }
    let entities = table.entities();
    let Ok(Some(loc0)) = shared.world_cell.entities().get(entities[0]) else {
        return false;
    };
    let entities_ptr = if cfg!(target_endian = "little") {
        entities.as_ptr().cast::<EntityBits>()
    } else {
        ptr::null()
    };
    let row0 = loc0.table_row;
    let data_count = query.data_term_indices.len();

    let mask = if data_count <= STACK_COL_CAP {
        let mut stack_cols = [MaybeUninit::<ColView>::uninit(); STACK_COL_CAP];
        for (i, &term_idx) in query.data_term_indices.iter().enumerate() {
            let term = &query.terms[term_idx];
            let view = match term.comp_id {
                None => empty_col_view(term),
                Some(comp_id) => build_dense_col_view_range(table, len, row0, term, comp_id),
            };
            stack_cols[i].write(view);
        }
        // SAFETY: Elements `0..data_count` were initialized in the loop immediately above.
        let cols_slice = unsafe {
            core::slice::from_raw_parts(stack_cols.as_ptr().cast::<ColView>(), data_count)
        };
        invoke_chunk_cb(worker, cb, user_data, entities_ptr, cols_slice, len, 0)
    } else {
        worker.scratch.col_views.clear();
        for &term_idx in &query.data_term_indices {
            let term = &query.terms[term_idx];
            let view = match term.comp_id {
                None => empty_col_view(term),
                Some(comp_id) => build_dense_col_view_range(table, len, row0, term, comp_id),
            };
            worker.scratch.col_views.push(view);
        }
        // Temporarily move `col_views` out so we can pass both `&mut WorkerSysCtx` and `&[ColView]`
        // into `invoke_chunk_cb`, then move the Vec back to preserve its heap capacity.
        let cols = core::mem::take(&mut worker.scratch.col_views);
        let mask = invoke_chunk_cb(worker, cb, user_data, entities_ptr, &cols, len, 0);
        worker.scratch.col_views = cols;
        mask
    };

    stamp_dirty_summary_ticks(table, query, mask & !CHUNK_STOP, shared.this_run);
    (mask & CHUNK_STOP) != 0
}

/// Updates `Column::get_summary_tick()` once per chunk for every bit set in `dirty_mask` (`0..=62`).
#[inline]
fn stamp_dirty_summary_ticks(
    table: &Table,
    query: &CompiledQuery,
    dirty_mask: u64,
    this_run: Tick,
) {
    if dirty_mask == 0 {
        return;
    }
    for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
        if (dirty_mask & (1u64 << col_idx)) == 0 {
            continue;
        }
        let term = &query.terms[term_idx];
        if !term.is_sparse
            && (term.flags & COL_FLAG_WRITE) != 0
            && (term.flags & COL_FLAG_UNTRACKED) == 0
            && let Some(comp_id) = term.comp_id
            && let Some(col) = table.get_column(comp_id)
            && let Some(summary) = col.get_summary_tick()
        {
            summary.set(this_run);
        }
    }
}

/// Returns a null-backed [`ColView`] representing an absent `?T` optional component column.
#[inline]
fn empty_col_view(term: &CompiledQueryTerm) -> ColView {
    ColView {
        ptr: ptr::null_mut(),
        added_ticks: ptr::null(),
        changed_ticks: ptr::null_mut(),
        stride: term.stride,
        flags: term.flags,
    }
}

/// Constructs a stack [`ChunkView`], calls `cb`, and syncs any `CmdBuf.cursor` advances back.
#[inline]
fn invoke_chunk_cb(
    worker: &mut WorkerSysCtx<'_, '_>,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
    entities: *const EntityBits,
    cols: &[ColView],
    len: usize,
    flags: u32,
) -> u64 {
    let raw_worker: *mut WorkerSysCtx<'_, '_> = ptr::from_mut(worker);
    let sys_ctx_ptr = raw_worker.cast::<SysCtx>();
    // SAFETY: Projecting `cmd_buf` through `raw_worker` avoids forming a second `&mut` that would
    // invalidate `sys_ctx_ptr`'s provenance under Stacked/Tree Borrows when Slot 6 receives both.
    let cmd_buf_ptr = unsafe { &raw mut (*raw_worker).cmd_buf };
    let chunk = ChunkView {
        sys_ctx: sys_ctx_ptr,
        entities,
        cols: if cols.is_empty() {
            ptr::null()
        } else {
            cols.as_ptr()
        },
        cmd_buf: cmd_buf_ptr,
        len,
        col_count: cols.len() as u32,
        last_run_tick: worker.shared.last_run.get(),
        this_run_tick: worker.shared.this_run.get(),
        flags,
        #[cfg(target_pointer_width = "32")]
        _wasm_pad: 0,
        dirty_col_mask: 0,
    };
    // SAFETY: `chunk` points to a valid host-initialized `ChunkView` for the duration of `cb`;
    // `user_data` validity is upheld by the caller of `for_each_chunk`.
    let mask = unsafe { cb(&chunk, user_data) };
    worker.cmd_slab.cursor = worker.cmd_buf.cursor.min(worker.cmd_slab.cap);
    mask
}

/// Slot 5 `entity_get` implementation (`is_mut == 1` stamps entity `changed_tick` and column `summary_tick`).
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn entity_get_impl(
    worker: &WorkerSysCtx<'_, '_>,
    query_idx: u32,
    entity: EntityBits,
    term_idx: u32,
    is_mut: u8,
) -> *mut u8 {
    let Some(query) = worker.shared.queries.get(query_idx as usize) else {
        return ptr::null_mut();
    };
    if (query.kind & QUERY_KIND_MESSAGE) != 0 {
        return ptr::null_mut();
    }
    let is_rel_target = (query.kind & QUERY_KIND_RELATION_TARGET) != 0;
    if is_rel_target && term_idx == 0 {
        return ptr::null_mut();
    }
    let Some(term) = query.terms.get(term_idx as usize) else {
        return ptr::null_mut();
    };
    if (term.flags & (TERM_FILTER_WITH | TERM_FILTER_WITHOUT)) != 0 {
        return ptr::null_mut();
    }
    let Some(comp_id) = term.comp_id else {
        return ptr::null_mut();
    };
    if is_mut != 0 && ((term.flags & COL_FLAG_WRITE) == 0 || worker.in_parallel_worker) {
        return ptr::null_mut();
    }
    let Some(e) = Entity::try_from_bits(entity.0) else {
        return ptr::null_mut();
    };
    let Ok(entity_cell) = worker.shared.world_cell.get_entity(e) else {
        return ptr::null_mut();
    };

    // Enforce the query's `With`/`Without`/required filters so `entity_get` cannot bypass
    // `FilteredAccessSet` disjointness guarantees. For single-term required queries, `get_mut_by_id`
    // / `get_by_id` below already validates presence in O(1), avoiding a redundant archetype lookup.
    if is_rel_target {
        if !relation_source_matches(
            worker.shared.world_cell,
            e,
            query.terms.get(1..).unwrap_or(&[]),
            worker.shared.last_run,
            worker.shared.this_run,
        ) {
            return ptr::null_mut();
        }
    } else if (query.terms.len() > 1 || (term.flags & COL_FLAG_OPTIONAL) != 0)
        && !archetype_matches(entity_cell.archetype(), query)
    {
        return ptr::null_mut();
    }

    if is_mut != 0 {
        let loc = entity_cell.location();
        // SAFETY: Query declared write access on `comp_id` in `FilteredAccessSet`, filter
        // predicates passed above, and `worker.in_parallel_worker` is false; `into_inner()`
        // stamps the entity's `changed_tick`, and we explicitly bump `summary_tick` below.
        let Ok(mut_untyped) = (unsafe { entity_cell.get_mut_by_id(comp_id) }) else {
            return ptr::null_mut();
        };
        let out_ptr = mut_untyped.into_inner().as_ptr();
        if (term.flags & COL_FLAG_UNTRACKED) == 0 && !term.is_sparse {
            // SAFETY: Read-only lookup into table column metadata (`AtomicTick`) for `loc.table_id`.
            let storages = unsafe { worker.shared.world_cell.storages() };
            if let Some(table) = storages.tables.get(loc.table_id)
                && let Some(col) = table.get_column(comp_id)
                && let Some(summary) = col.get_summary_tick()
            {
                summary.set(worker.shared.this_run);
            }
        }
        out_ptr
    } else {
        // SAFETY: Query declared read access on `comp_id` in `FilteredAccessSet`; `get_by_id`
        // performs a pure read and does not touch `changed_tick` or `summary_tick`.
        unsafe { entity_cell.get_by_id(comp_id) }
            .map_or(ptr::null_mut(), |ptr| ptr.as_ptr().cast_mut())
    }
}

/// Slot 4 `res_ptr` implementation: returns a raw pointer to a declared singleton POD resource
/// or read-only `DynamicStates` discriminant slot.
pub(crate) fn res_ptr_impl(worker: &WorkerSysCtx<'_, '_>, res_idx: u32, is_mut: u8) -> *mut u8 {
    let Some(res) = worker.shared.resources.get(res_idx as usize) else {
        return ptr::null_mut();
    };
    if is_mut != 0 && (!res.writable || worker.in_parallel_worker) {
        return ptr::null_mut();
    }
    if res.is_state {
        return if is_mut == 0 {
            res.state_slot_ptr
                .map_or(ptr::null_mut(), |addr| addr as *mut u8)
        } else {
            ptr::null_mut()
        };
    }
    let Some(comp_id) = res.comp_id else {
        return ptr::null_mut();
    };
    if is_mut != 0 {
        // SAFETY: System declared mutable resource access on `comp_id` in `FilteredAccessSet`.
        unsafe { worker.shared.world_cell.get_resource_mut_by_id(comp_id) }
            .map_or(ptr::null_mut(), |m| m.into_inner().as_ptr())
    } else {
        // SAFETY: System declared read resource access on `comp_id` in `FilteredAccessSet`.
        unsafe { worker.shared.world_cell.get_resource_by_id(comp_id) }
            .map_or(ptr::null_mut(), |ptr| ptr.as_ptr().cast_mut())
    }
}
