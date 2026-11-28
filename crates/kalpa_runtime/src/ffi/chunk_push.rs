//! Unified Slot 2 `for_each_chunk` push iteration and Slot 5 `entity_get` lookup.

use core::alloc::Layout;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bevy::ecs::change_detection::Tick;
use bevy::ecs::component::ComponentId;
use bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy::prelude::Entity;
use bevy::tasks::ComputeTaskPool;
use kalpa_abi::{
    CHUNK_STOP, COL_FLAG_OPTIONAL, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED, COL_FLAG_WRITE,
    ChunkCallbackFn, ChunkView, CmdBuf, ColView, EntityBits, ExportedEntryFn, FOR_EACH_PAR,
    HandleId, KalpaResult, QUERY_KIND_MESSAGE, SysCtx, TERM_FILTER_ADDED, TERM_FILTER_CHANGED,
    TERM_FILTER_WITHOUT,
};
use parking_lot::Mutex;

use super::registry::{DynamicMessageQueues, MessageCursorKey};

const _: () = {
    assert!(size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4);
    assert!(size_of::<Entity>() == size_of::<EntityBits>());
    assert!(align_of::<Entity>() == align_of::<EntityBits>());
};

/// 16-byte-aligned host-owned slab backing a [`CmdBuf`].
pub(crate) struct OwnedCmdSlab {
    ptr: Option<NonNull<u8>>,
    pub(crate) cursor: usize,
    cap: usize,
}

// SAFETY: `OwnedCmdSlab` uniquely owns its heap allocation; only moved or accessed exclusively.
unsafe impl Send for OwnedCmdSlab {}
// SAFETY: `OwnedCmdSlab` is only shared via `&mut` or exclusive ownership transfer.
unsafe impl Sync for OwnedCmdSlab {}

impl OwnedCmdSlab {
    pub(crate) fn empty() -> Self {
        Self {
            ptr: None,
            cursor: 0,
            cap: 0,
        }
    }

    pub(crate) fn as_cmd_buf(&self) -> CmdBuf {
        CmdBuf {
            ptr: self
                .ptr
                .map_or(NonNull::<u8>::dangling().as_ptr(), NonNull::as_ptr),
            cursor: self.cursor,
            cap: self.cap,
        }
    }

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
        // SAFETY: `new_cap >= 4096 > 0` and alignment `16` is a power of two.
        let raw = unsafe { std::alloc::alloc(new_layout) };
        let Some(new_ptr) = NonNull::new(raw) else {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        };
        if let Some(old_ptr) = self.ptr {
            if self.cursor > 0 {
                // SAFETY: `old_ptr` has `self.cursor` valid bytes and `new_ptr` is disjoint and >= `self.cursor`.
                unsafe {
                    ptr::copy_nonoverlapping(old_ptr.as_ptr(), new_ptr.as_ptr(), self.cursor)
                };
            }
            if let Ok(old_layout) = Layout::from_size_align(self.cap, 16) {
                // SAFETY: `old_ptr` was allocated with `old_layout`.
                unsafe { std::alloc::dealloc(old_ptr.as_ptr(), old_layout) };
            }
        }
        self.ptr = Some(new_ptr);
        self.cap = new_cap;
        Ok(())
    }

    pub(crate) fn as_written_slice(&self) -> &[u8] {
        let Some(ptr) = self.ptr else {
            return &[];
        };
        if self.cursor == 0 {
            return &[];
        }
        // SAFETY: `ptr` is valid for `self.cursor <= self.cap` initialized bytes.
        unsafe { core::slice::from_raw_parts(ptr.as_ptr(), self.cursor) }
    }
}

impl Drop for OwnedCmdSlab {
    fn drop(&mut self) {
        if let Some(ptr) = self.ptr.take()
            && self.cap > 0
            && let Ok(layout) = Layout::from_size_align(self.cap, 16)
        {
            // SAFETY: `ptr` was allocated in `grow` with `layout`.
            unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
        }
    }
}

/// Pre-resolved query term metadata stored on a compiled dynamic system/observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledQueryTerm {
    pub(crate) handle: HandleId,
    pub(crate) comp_id: Option<ComponentId>,
    pub(crate) stride: u32,
    pub(crate) is_sparse: bool,
    pub(crate) flags: u32,
}

/// Pre-resolved query descriptor stored on a compiled dynamic system/observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledQuery {
    pub(crate) kind: u32,
    pub(crate) schema_hash: u64,
    pub(crate) terms: Vec<CompiledQueryTerm>,
    pub(crate) data_term_indices: Vec<usize>,
}

/// Pre-resolved resource access metadata stored on a compiled dynamic system/observer.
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

// SAFETY: `SharedSysData` only shares read-only metadata and Bevy `UnsafeWorldCell` whose disjoint
// accesses are guaranteed by `FilteredAccessSet` and Bevy's scheduler.
unsafe impl Sync for SharedSysData<'_> {}
// SAFETY: Same as `Sync` above.
unsafe impl Send for SharedSysData<'_> {}

/// Stack-resident per-worker execution context passed as `*mut SysCtx`.
pub(crate) struct WorkerSysCtx<'a, 'w> {
    pub(crate) shared: &'a SharedSysData<'w>,
    pub(crate) cmd_slab: OwnedCmdSlab,
    pub(crate) cmd_buf: CmdBuf,
    pub(crate) sparse_gather: Vec<Vec<*mut u8>>,
    pub(crate) col_views: Vec<ColView>,
}

impl<'a, 'w> WorkerSysCtx<'a, 'w> {
    pub(crate) fn new(shared: &'a SharedSysData<'w>) -> Self {
        let cmd_slab = OwnedCmdSlab::empty();
        let cmd_buf = cmd_slab.as_cmd_buf();
        Self {
            shared,
            cmd_slab,
            cmd_buf,
            sparse_gather: Vec::new(),
            col_views: Vec::new(),
        }
    }

    pub(crate) fn sync_cmd_cursor(&mut self, incoming: &CmdBuf) {
        self.cmd_slab.cursor = incoming.cursor.min(self.cmd_slab.cap);
        self.cmd_buf.cursor = self.cmd_slab.cursor;
    }

    pub(crate) fn grow_cmd_buf(&mut self, incoming: &mut CmdBuf, min_bytes: usize) -> KalpaResult {
        if !incoming.ptr.is_null() && incoming.cap > 0 {
            self.sync_cmd_cursor(incoming);
        } else {
            self.cmd_slab.cursor = self.cmd_buf.cursor.min(self.cmd_slab.cap);
            self.cmd_buf.cursor = self.cmd_slab.cursor;
        }
        if let Err(err) = self.cmd_slab.grow(min_bytes) {
            return err;
        }
        self.cmd_buf = self.cmd_slab.as_cmd_buf();
        *incoming = self.cmd_buf;
        KalpaResult::OK
    }

    pub(crate) fn finish_into(mut self, out: &mut Vec<OwnedCmdSlab>) {
        self.cmd_slab.cursor = self.cmd_buf.cursor.min(self.cmd_slab.cap);
        if self.cmd_slab.cursor > 0 {
            out.push(self.cmd_slab);
        }
    }
}

#[derive(Copy, Clone)]
struct SendChunkCb {
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
}

// SAFETY: `FOR_EACH_PAR` callers guarantee `cb` and `user_data` are safe to invoke concurrently across worker threads.
unsafe impl Send for SendChunkCb {}
// SAFETY: Same as `Send`.
unsafe impl Sync for SendChunkCb {}

/// Slot 2 `for_each_chunk` implementation supporting sequential, parallel, and message-queue push.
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

    if (query.kind & QUERY_KIND_MESSAGE) != 0 {
        return push_message_chunks(worker, query, cb, user_data);
    }

    if query.data_term_indices.len() > 63 {
        return KalpaResult::ERR_INVALID_ARG;
    }

    let archetypes = shared.world_cell.archetypes();
    let mut matching_tables: Vec<(bevy::ecs::storage::TableId, usize)> = Vec::new();
    let mut seen_tables = std::collections::HashSet::new();
    for arch in archetypes.iter() {
        if arch.is_empty() {
            continue;
        }
        if !archetype_matches(arch, query) {
            continue;
        }
        if seen_tables.insert(arch.table_id().as_u32()) {
            matching_tables.push((arch.table_id(), arch.entities().len()));
        }
    }

    if matching_tables.is_empty() {
        return KalpaResult::OK;
    }

    let total_rows: usize = matching_tables.iter().map(|(_, n)| *n).sum();
    let run_par = (flags & FOR_EACH_PAR) != 0 && matching_tables.len() > 1 && total_rows >= 64;

    if !run_par {
        for (table_id, _) in matching_tables {
            let stop = push_table_chunk(worker, query, table_id, cb, user_data);
            if stop {
                break;
            }
        }
        worker.cmd_slab.cursor = worker.cmd_buf.cursor.min(worker.cmd_slab.cap);
        return KalpaResult::OK;
    }

    let stop_flag = AtomicBool::new(false);
    let send_cb = SendChunkCb { cb, user_data };
    ComputeTaskPool::get().scope(|scope| {
        for (table_id, _) in matching_tables {
            let stop_ref = &stop_flag;
            scope.spawn(async move {
                let send_cb = send_cb;
                if stop_ref.load(Ordering::Relaxed) {
                    return;
                }
                let mut local_worker = WorkerSysCtx::new(shared);
                let stop = push_table_chunk(
                    &mut local_worker,
                    query,
                    table_id,
                    send_cb.cb,
                    send_cb.user_data,
                );
                if stop {
                    stop_ref.store(true, Ordering::Relaxed);
                }
                let mut cmds = shared.worker_cmds.lock();
                local_worker.finish_into(&mut cmds);
            });
        }
    });

    KalpaResult::OK
}

fn push_message_chunks(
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
    // in `FilteredAccessSet`, and observers/once runners execute with exclusive `&mut World` access.
    let Some(mut queues) =
        (unsafe { shared.world_cell.get_resource_mut::<DynamicMessageQueues>() })
    else {
        return KalpaResult::ERR_NOT_FOUND;
    };

    let key = MessageCursorKey {
        mod_name: shared.mod_name.to_owned(),
        sys_name: shared.sys_name.to_owned(),
        msg_schema_hash: query.schema_hash,
    };
    let cursor = queues.cursor(&key);
    let Some(ch) = queues.channel_mut(term.handle) else {
        return KalpaResult::OK;
    };

    let elem_size = ch.elem_size;
    let (a_len, b_len, a_ptr, b_ptr, next_cursor) = match NonZeroUsize::new(elem_size) {
        None => {
            let (a_cnt, b_cnt, next) = ch.unread_zst_counts(cursor);
            let d = NonNull::<u8>::dangling().as_ptr();
            (a_cnt, b_cnt, d, d, next)
        }
        Some(nz) => {
            let (sa, sb, next) = ch.unread_slices(cursor);
            let a_cnt = sa.len() / nz.get();
            let b_cnt = sb.len() / nz.get();
            let ap = if a_cnt > 0 {
                sa.as_mut_ptr()
            } else {
                NonNull::<u8>::dangling().as_ptr()
            };
            let bp = if b_cnt > 0 {
                sb.as_mut_ptr()
            } else {
                NonNull::<u8>::dangling().as_ptr()
            };
            (a_cnt, b_cnt, ap, bp, next)
        }
    };

    let mut consumed = cursor;
    let mut stopped = false;
    if a_len > 0 {
        let col = ColView {
            ptr: a_ptr,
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
            a_len,
            QUERY_KIND_MESSAGE,
        );
        consumed = consumed.saturating_add(a_len);
        if (mask & CHUNK_STOP) != 0 {
            stopped = true;
        }
    }
    if !stopped && b_len > 0 {
        let col = ColView {
            ptr: b_ptr,
            added_ticks: ptr::null(),
            changed_ticks: ptr::null_mut(),
            stride: elem_size as u32,
            flags: term.flags,
        };
        let _ = invoke_chunk_cb(
            worker,
            cb,
            user_data,
            ptr::null(),
            &[col],
            b_len,
            QUERY_KIND_MESSAGE,
        );
        consumed = consumed.saturating_add(b_len);
    }

    let _ = next_cursor;
    queues.set_cursor(key, consumed);
    KalpaResult::OK
}

fn archetype_matches(arch: &bevy::ecs::archetype::Archetype, query: &CompiledQuery) -> bool {
    for term in &query.terms {
        let Some(comp_id) = term.comp_id else {
            return false;
        };
        if (term.flags & TERM_FILTER_WITHOUT) != 0 {
            if arch.contains(comp_id) {
                return false;
            }
            continue;
        }
        if (term.flags & COL_FLAG_OPTIONAL) != 0 {
            continue;
        }
        if !arch.contains(comp_id) {
            return false;
        }
    }
    true
}

fn push_table_chunk(
    worker: &mut WorkerSysCtx<'_, '_>,
    query: &CompiledQuery,
    table_id: bevy::ecs::storage::TableId,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> bool {
    let shared = worker.shared;
    // SAFETY: Caller's `FilteredAccessSet` guarantees disjoint component access for this table's columns.
    let storages = unsafe { shared.world_cell.storages() };
    let Some(table) = storages.tables.get(table_id) else {
        return false;
    };
    let len = table.entity_count() as usize;
    if len == 0 {
        return false;
    }

    // Check dense `Changed` summary ticks before building columns.
    for &term_idx in &query.data_term_indices {
        let term = &query.terms[term_idx];
        if (term.flags & TERM_FILTER_CHANGED) != 0
            && (term.flags & COL_FLAG_UNTRACKED) == 0
            && !term.is_sparse
            && let Some(comp_id) = term.comp_id
            && let Some(col) = table.get_column(comp_id)
            && let Some(summary) = col.get_summary_tick()
            && !summary
                .get()
                .is_newer_than(shared.last_run, shared.this_run)
        {
            return false;
        }
    }

    worker.col_views.clear();
    let mut sparse_slot = 0usize;
    let entities = table.entities();

    for &term_idx in &query.data_term_indices {
        let term = &query.terms[term_idx];
        let Some(comp_id) = term.comp_id else {
            worker.col_views.push(empty_col_view(term));
            continue;
        };

        if term.is_sparse {
            let Some(sparse_set) = storages.sparse_sets.get(comp_id) else {
                worker.col_views.push(empty_col_view(term));
                continue;
            };
            if sparse_slot >= worker.sparse_gather.len() {
                worker.sparse_gather.push(Vec::new());
            }
            let gather = &mut worker.sparse_gather[sparse_slot];
            sparse_slot += 1;
            gather.clear();
            gather.reserve(len);
            let mut any_present = false;
            for &entity in entities {
                if let Some(ptr) = sparse_set.get(entity) {
                    gather.push(ptr.as_ptr().cast_mut());
                    any_present = true;
                } else {
                    gather.push(ptr::null_mut());
                }
            }
            if !any_present && (term.flags & COL_FLAG_OPTIONAL) != 0 {
                worker.col_views.push(empty_col_view(term));
                continue;
            }
            worker.col_views.push(ColView {
                ptr: gather.as_mut_ptr().cast::<u8>(),
                added_ticks: ptr::null(),
                changed_ticks: ptr::null_mut(),
                stride: term.stride,
                flags: term.flags | COL_FLAG_SPARSE,
            });
            continue;
        }

        let Some(col) = table.get_column(comp_id) else {
            worker.col_views.push(empty_col_view(term));
            continue;
        };

        let Ok(Some(row0)) = shared.world_cell.entities().get(entities[0]) else {
            worker.col_views.push(empty_col_view(term));
            continue;
        };
        // SAFETY: `len == table.entity_count() > 0` and `row0.table_row` is row 0 of this table.
        let data_ptr = unsafe { col.get_data_unchecked(row0.table_row) }
            .as_ptr()
            .cast_mut();
        let added_ticks = if (term.flags & TERM_FILTER_ADDED) != 0 {
            // SAFETY: `len` matches `table.entity_count()`.
            unsafe { col.get_added_ticks_slice(len) }
                .as_ptr()
                .cast::<u32>()
        } else {
            ptr::null()
        };
        let changed_ticks = if (term.flags & (COL_FLAG_WRITE | TERM_FILTER_CHANGED)) != 0 {
            // SAFETY: `len` matches `table.entity_count()`, and `UnsafeCell<Tick>` is 4B-aligned `u32`.
            unsafe { col.get_changed_ticks_slice(len) }.as_ptr() as *mut u32
        } else {
            ptr::null_mut()
        };
        worker.col_views.push(ColView {
            ptr: data_ptr,
            added_ticks,
            changed_ticks,
            stride: term.stride,
            flags: term.flags,
        });
    }

    let cols = core::mem::take(&mut worker.col_views);
    let entities_ptr = if cfg!(target_endian = "little") {
        entities.as_ptr().cast::<EntityBits>()
    } else {
        ptr::null()
    };
    let mask = invoke_chunk_cb(worker, cb, user_data, entities_ptr, &cols, len, 0);
    worker.col_views = cols;

    let dirty_mask = mask & !CHUNK_STOP;
    if dirty_mask != 0 {
        for (col_idx, &term_idx) in query.data_term_indices.iter().enumerate() {
            if (dirty_mask & (1u64 << col_idx)) == 0 {
                continue;
            }
            let term = &query.terms[term_idx];
            if term.is_sparse {
                continue;
            }
            if let Some(comp_id) = term.comp_id
                && let Some(col) = table.get_column(comp_id)
                && let Some(summary) = col.get_summary_tick()
            {
                summary.set(shared.this_run);
            }
        }
    }

    (mask & CHUNK_STOP) != 0
}

fn empty_col_view(term: &CompiledQueryTerm) -> ColView {
    ColView {
        ptr: ptr::null_mut(),
        added_ticks: ptr::null(),
        changed_ticks: ptr::null_mut(),
        stride: term.stride,
        flags: term.flags,
    }
}

fn invoke_chunk_cb(
    worker: &mut WorkerSysCtx<'_, '_>,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
    entities: *const EntityBits,
    cols: &[ColView],
    len: usize,
    flags: u32,
) -> u64 {
    let sys_ctx_ptr = (worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
    let cmd_buf_ptr = &mut worker.cmd_buf as *mut CmdBuf;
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
        dirty_col_mask: 0,
    };
    // SAFETY: `chunk` points to valid host-initialized `ChunkView` for the duration of the call;
    // `user_data` validity is upheld by the caller of `for_each_chunk`.
    let mask = unsafe { cb(&chunk, user_data) };
    worker.cmd_slab.cursor = worker.cmd_buf.cursor.min(worker.cmd_slab.cap);
    mask
}

/// Slot 5 `entity_get` implementation (`is_mut == 1` stamps entity `changed_tick` and column `summary_tick`).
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
    let Some(term) = query.terms.get(term_idx as usize) else {
        return ptr::null_mut();
    };
    let Some(comp_id) = term.comp_id else {
        return ptr::null_mut();
    };
    if is_mut != 0 && (term.flags & COL_FLAG_WRITE) == 0 {
        return ptr::null_mut();
    }
    let Some(e) = Entity::try_from_bits(entity.0) else {
        return ptr::null_mut();
    };
    let Ok(entity_cell) = worker.shared.world_cell.get_entity(e) else {
        return ptr::null_mut();
    };

    if is_mut != 0 {
        let loc = entity_cell.location();
        // SAFETY: Query declared write access on `comp_id` in `FilteredAccessSet`;
        // `into_inner()` marks `changed_tick`, and we explicitly stamp `summary_tick` below.
        let Ok(mut_untyped) = (unsafe { entity_cell.get_mut_by_id(comp_id) }) else {
            return ptr::null_mut();
        };
        let out_ptr = mut_untyped.into_inner().as_ptr();
        if (term.flags & COL_FLAG_UNTRACKED) == 0 && !term.is_sparse {
            // SAFETY: Read-only access to table column metadata (`AtomicTick`) matching `loc.table_id`.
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
        // SAFETY: Query declared read access on `comp_id` in `FilteredAccessSet`;
        // `get_by_id` does not modify `changed_tick` or `summary_tick`.
        let Some(ptr) = (unsafe { entity_cell.get_by_id(comp_id) }) else {
            return ptr::null_mut();
        };
        ptr.as_ptr().cast_mut()
    }
}

/// Returns a pointer to a declared singleton resource (`Slot 4`).
pub(crate) fn res_ptr_impl(worker: &WorkerSysCtx<'_, '_>, res_idx: u32, is_mut: u8) -> *mut u8 {
    let Some(res) = worker.shared.resources.get(res_idx as usize) else {
        return ptr::null_mut();
    };
    if is_mut != 0 && !res.writable {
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
        // SAFETY: System declared mutable access on `comp_id` in `FilteredAccessSet`.
        let Some(mut_untyped) =
            (unsafe { worker.shared.world_cell.get_resource_mut_by_id(comp_id) })
        else {
            return ptr::null_mut();
        };
        mut_untyped.into_inner().as_ptr()
    } else {
        // SAFETY: System declared read access on `comp_id` in `FilteredAccessSet`.
        let Some(ptr) = (unsafe { worker.shared.world_cell.get_resource_by_id(comp_id) }) else {
            return ptr::null_mut();
        };
        ptr.as_ptr().cast_mut()
    }
}

/// Helper to construct an `Arc<Vec<Option<ExportedEntryFn>>>` snapshot safely.
#[allow(dead_code)]
pub(crate) fn _keep_arc_import(_: &Arc<Vec<Option<ExportedEntryFn>>>) {}
