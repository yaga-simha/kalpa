//! Isolated per-module heap allocator backed by `talc` v5 [`TalcLock`].
//!
//! # Intent
//!
//! Sandbox every dynamic guest heap allocation (from `.cdylib` `#[global_allocator]` or JIT
//! scratch allocations) inside a bounded, per-module arena so a buggy or leaking script can never
//! exhaust host memory or leave dangling heap allocations after unload.
//!
//! # How It Delivers
//!
//! Guest modules allocate through ABI Slots `7..=9` (`mem_alloc`, `mem_realloc`, `mem_dealloc`),
//! which forward to [`ModHeap`]:
//!
//! ```text
//! Guest GlobalAlloc / Slots 7..=9
//!   └─► ModHeap (TalcLock<RawMutex, HostSlabSource>)
//!         └─► HostSlabSource
//!               ├─ geometric slabs: 64 KiB -> 128 KiB -> ... (up to limit_bytes)
//!               └─ Drop: frees every Vec<(ptr, Layout)> slab in O(1) batches
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Hard byte quota:** [`HostSlabSource`] checks `limit_bytes` (default
//!   [`DEFAULT_MOD_HEAP_LIMIT`] = 16 MiB) before claiming a new slab from [`std::alloc::alloc`],
//!   returning `NULL` cleanly instead of aborting the host process.
//! - **O(1) bulk reclamation on unload:** [`ModHeap`] must only be dropped as Step 2 of module
//!   eviction (strictly after all guest systems, observers, and exports are disarmed, and strictly
//!   before releasing executable pages in Step 3). Surviving POD entities in Bevy's ECS remain
//!   untouched.
//!
//! # Outcomes
//!
//! Guests get fast thread-safe `alloc`/`realloc`/`dealloc` with in-place resize support, and
//! unloading a module guarantees 100% slab reclamation even if the guest leaked pointers.
//!
//! # Why `unsafe` Is Needed Here
//!
//! Implementing a raw allocator requires calling [`std::alloc::alloc`] / [`std::alloc::dealloc`],
//! handing raw slab pointers to `talc`'s [`Source`] / [`Talc::claim`] API, and exposing
//! C-ABI-compatible `realloc`/`dealloc` methods whose pointer-provenance preconditions must be
//! upheld by callers.
//!
//! # Examples
//!
//! ```rust,ignore
//! let heap = ModHeap::new(256 * 1024);
//! let ptr = heap.alloc(1024, 16);
//! assert!(!ptr.is_null());
//! // Dropping `heap` releases every backing OS slab even without calling `heap.dealloc(...)`.
//! drop(heap);
//! ```

use core::alloc::Layout;
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use std::alloc::{alloc, dealloc};

use parking_lot::RawMutex;
use talc::{TalcLock, base::CHUNK_UNIT, base::Talc, base::binning::Binning, source::Source};

/// Default per-module heap cap (`16 MiB`).
pub const DEFAULT_MOD_HEAP_LIMIT: usize = 16 * 1024 * 1024;
/// Initial backing slab size (`64 KiB`) before geometric doubling.
const INITIAL_SLAB_BYTES: usize = 64 * 1024;

/// Host slab source growing geometrically from `64 KiB` up to `limit_bytes` and freeing all slabs on drop.
///
/// Implements `talc` v5's [`Source`] trait so [`TalcLock`] can request additional backing slabs
/// on demand without re-entering the lock.
#[derive(Debug)]
pub struct HostSlabSource {
    slabs: Vec<(*mut u8, Layout)>,
    next_slab_bytes: usize,
    total_bytes: usize,
    limit_bytes: usize,
}

// SAFETY: `HostSlabSource` exclusively owns every `(ptr, layout)` heap slab recorded in
// `self.slabs`; no external aliasing exists once the allocator is moved across threads, and
// `Drop` deallocates every slab via the global allocator (which is thread-safe).
unsafe impl Send for HostSlabSource {}

impl HostSlabSource {
    /// Creates an empty slab source enforcing `limit_bytes` across all acquired slabs.
    fn new(limit_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            next_slab_bytes: INITIAL_SLAB_BYTES,
            total_bytes: 0,
            limit_bytes,
        }
    }
}

impl Drop for HostSlabSource {
    fn drop(&mut self) {
        for (ptr, layout) in self.slabs.drain(..) {
            // SAFETY: Every `(ptr, layout)` pushed in `Source::acquire` was allocated via
            // `std::alloc::alloc(layout)` with `layout.size() > 0`, and `drain(..)` visits
            // each entry at most once.
            unsafe { dealloc(ptr, layout) };
        }
        self.total_bytes = 0;
    }
}

// SAFETY: `acquire` obtains fresh slabs directly via `std::alloc::alloc` (never re-entering
// `TalcLock`), validates the byte quota before claiming, releases the slab immediately if
// `talc.claim` rejects it, and frees all retained slabs in `HostSlabSource::drop`.
unsafe impl Source for HostSlabSource {
    fn acquire<B: Binning>(talc: &mut Talc<Self, B>, layout: Layout) -> Result<(), ()> {
        let mut needed = layout
            .size()
            .saturating_add(layout.align())
            .saturating_add(CHUNK_UNIT * 2);
        if !talc.is_metadata_established() {
            needed = needed.saturating_add(talc::min_first_heap_layout::<B>().size());
        }
        let remaining = talc
            .source
            .limit_bytes
            .saturating_sub(talc.source.total_bytes);
        if remaining < needed {
            return Err(());
        }

        let slab_size = talc.source.next_slab_bytes.max(needed).min(remaining);
        let slab_align = layout.align().max(16);
        let slab_layout = Layout::from_size_align(slab_size, slab_align).map_err(|_| ())?;

        // SAFETY: `slab_size >= needed > 0` and `slab_align` is a non-zero power of two
        // validated by `Layout::from_size_align`.
        let ptr = unsafe { alloc(slab_layout) };
        if ptr.is_null() {
            return Err(());
        }

        // SAFETY: `ptr` points to `slab_size` writable, unaliased bytes owned by `HostSlabSource`
        // until `HostSlabSource::drop` (after `Talc` stops using them).
        if unsafe { talc.claim(ptr, slab_size) }.is_none() {
            // SAFETY: `talc.claim` rejected `ptr`, so no allocator metadata references it;
            // `slab_layout` matches the `alloc` call immediately above.
            unsafe { dealloc(ptr, slab_layout) };
            return Err(());
        }

        talc.source.slabs.push((ptr, slab_layout));
        talc.source.total_bytes = talc.source.total_bytes.saturating_add(slab_size);
        talc.source.next_slab_bytes = talc.source.next_slab_bytes.saturating_mul(2);
        Ok(())
    }
}

/// Thread-safe, quota-enforced per-module heap with O(1) slab reclamation on drop.
///
/// Backed by `talc` v5's [`TalcLock`] paired with `parking_lot::RawMutex`. Guest modules access
/// this allocator indirectly through ABI Slots `7..=9` (`mem_alloc`, `mem_realloc`, `mem_dealloc`).
pub struct ModHeap {
    inner: TalcLock<RawMutex, HostSlabSource>,
}

impl core::fmt::Debug for ModHeap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let guard = self.inner.lock();
        f.debug_struct("ModHeap")
            .field("total_bytes", &guard.source.total_bytes)
            .field("limit_bytes", &guard.source.limit_bytes)
            .field("slab_count", &guard.source.slabs.len())
            .finish()
    }
}

impl ModHeap {
    /// Creates a new isolated module heap capped at `limit_bytes` (defaults to `16 MiB` if `0`).
    pub fn new(limit_bytes: usize) -> Self {
        let cap = if limit_bytes == 0 {
            DEFAULT_MOD_HEAP_LIMIT
        } else {
            limit_bytes
        };
        Self {
            inner: TalcLock::new(HostSlabSource::new(cap)),
        }
    }

    /// Returns a well-aligned dangling non-null pointer for zero-sized allocations, or null if
    /// `align` is not a power of two.
    fn zero_sized_ptr(align: usize) -> *mut u8 {
        match NonZeroUsize::new(align) {
            Some(nz) if align.is_power_of_two() => NonNull::<u8>::without_provenance(nz).as_ptr(),
            _ => ptr::null_mut(),
        }
    }

    /// Allocates `size` bytes with `align` from this module's heap, returning null on failure.
    pub fn alloc(&self, size: usize, align: usize) -> *mut u8 {
        let align = align.max(1);
        if size == 0 {
            return Self::zero_sized_ptr(align);
        }
        let Ok(layout) = Layout::from_size_align(size, align) else {
            return ptr::null_mut();
        };
        // SAFETY: `layout` has non-zero size (`size > 0`) and valid power-of-two alignment,
        // and the `TalcLock` guard provides exclusive mutable access to the allocator.
        unsafe { self.inner.lock().allocate(layout) }.map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    /// Reallocates `ptr` from `old_size` to `new_size` preserving the minimum of both sizes.
    ///
    /// Attempts an in-place resize first via `Talc::try_realloc_in_place` before falling back
    /// to allocate + copy + deallocate.
    ///
    /// # Safety
    /// - If `ptr` is non-null and `old_size > 0`, `ptr` MUST have been allocated by this `ModHeap`
    ///   with `(old_size, align)` and MUST not be aliased.
    pub unsafe fn realloc(
        &self,
        ptr: *mut u8,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> *mut u8 {
        let align = align.max(1);
        if ptr.is_null() || old_size == 0 {
            return self.alloc(new_size, align);
        }
        if new_size == 0 {
            // SAFETY: Caller guarantees `ptr` was allocated by this `ModHeap` with `(old_size, align)`.
            unsafe { self.dealloc(ptr, old_size, align) };
            return Self::zero_sized_ptr(align);
        }
        let (Ok(old_layout), Ok(new_layout)) = (
            Layout::from_size_align(old_size, align),
            Layout::from_size_align(new_size, align),
        ) else {
            return ptr::null_mut();
        };

        let mut guard = self.inner.lock();
        // SAFETY: Caller guarantees `ptr` is a live, unaliased allocation from this `ModHeap`
        // matching `old_layout`, and `new_size > 0`.
        if unsafe { guard.try_realloc_in_place(ptr, old_layout, new_size) } {
            return ptr;
        }
        // SAFETY: `new_layout` is non-zero and valid; `guard` holds exclusive access to `Talc`.
        let Some(new_ptr) = (unsafe { guard.allocate(new_layout) }) else {
            return ptr::null_mut();
        };
        let copy_len = old_size.min(new_size);
        // SAFETY: `ptr` is readable for `old_size >= copy_len` bytes, `new_ptr` is a freshly
        // allocated disjoint block of `new_size >= copy_len` bytes, and `ptr` is freed once
        // immediately after the copy.
        unsafe {
            ptr::copy_nonoverlapping(ptr, new_ptr.as_ptr(), copy_len);
            guard.deallocate(ptr, old_layout);
        }
        new_ptr.as_ptr()
    }

    /// Frees `ptr` previously allocated with `(size, align)` from this `ModHeap`.
    ///
    /// # Safety
    /// - If `ptr` is non-null and `size > 0`, `ptr` MUST have been allocated by this `ModHeap`
    ///   with `(size, align)` and MUST not be freed more than once.
    pub unsafe fn dealloc(&self, ptr: *mut u8, size: usize, align: usize) {
        if ptr.is_null() || size == 0 {
            return;
        }
        let Ok(layout) = Layout::from_size_align(size, align.max(1)) else {
            return;
        };
        // SAFETY: Caller guarantees `ptr` is a live allocation matching `layout` from this
        // `ModHeap` and is not double-freed.
        unsafe { self.inner.lock().deallocate(ptr, layout) };
    }

    /// Returns total host slab bytes currently claimed by this heap.
    pub fn total_slab_bytes(&self) -> usize {
        self.inner.lock().source.total_bytes
    }

    /// Returns the hard byte quota configured for this heap.
    pub fn limit_bytes(&self) -> usize {
        self.inner.lock().source.limit_bytes
    }

    /// Returns the number of host slabs backing this heap.
    pub fn slab_count(&self) -> usize {
        self.inner.lock().source.slabs.len()
    }
}
