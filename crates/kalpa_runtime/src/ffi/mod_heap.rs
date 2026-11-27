//! Isolated per-module heap allocator backed by `talc` v5 `TalcLock`.

use core::alloc::Layout;
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use std::alloc::{alloc, dealloc};

use parking_lot::RawMutex;
use talc::{
    DefaultBinning, TalcLock, base::CHUNK_UNIT, base::Talc, base::binning::Binning, source::Source,
};

/// Default per-module heap cap (`16 MiB`).
pub const DEFAULT_MOD_HEAP_LIMIT: usize = 16 * 1024 * 1024;
const INITIAL_SLAB_BYTES: usize = 64 * 1024;

/// Host slab source growing geometrically from `64 KiB` up to `limit_bytes` and freeing all slabs on drop.
#[derive(Debug)]
pub struct HostSlabSource {
    slabs: Vec<(*mut u8, Layout)>,
    next_slab_bytes: usize,
    total_bytes: usize,
    limit_bytes: usize,
}

// SAFETY: `HostSlabSource` exclusively owns the heap-allocated slabs and frees them on drop.
unsafe impl Send for HostSlabSource {}

impl HostSlabSource {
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
            // SAFETY: Every `(ptr, layout)` pair in `self.slabs` was allocated via `std::alloc::alloc(layout)`.
            unsafe { dealloc(ptr, layout) };
        }
        self.total_bytes = 0;
    }
}

// SAFETY: `acquire` obtains fresh slabs directly via `std::alloc::alloc` (never touching `TalcLock`),
// validates quota before claiming, and frees slabs cleanly on `Drop`.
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

        // SAFETY: `slab_size >= needed > 0` and `slab_align` is a non-zero power of two.
        let ptr = unsafe { alloc(slab_layout) };
        if ptr.is_null() {
            return Err(());
        }

        // SAFETY: `ptr` points to `slab_size` writable, unaliased bytes valid until `HostSlabSource::drop`.
        if unsafe { talc.claim(ptr, slab_size) }.is_none() {
            // SAFETY: Claim failed; `ptr` was just allocated with `slab_layout` and is unused.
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

    /// Allocates `size` bytes with `align` from this module's heap, returning null on failure.
    pub fn alloc(&self, size: usize, align: usize) -> *mut u8 {
        let align = align.max(1);
        let Some(align_nz) = NonZeroUsize::new(align) else {
            return ptr::null_mut();
        };
        if size == 0 {
            return if align.is_power_of_two() {
                NonNull::<u8>::without_provenance(align_nz).as_ptr()
            } else {
                ptr::null_mut()
            };
        }
        let Ok(layout) = Layout::from_size_align(size, align) else {
            return ptr::null_mut();
        };
        // SAFETY: `layout` has non-zero size and valid power-of-two alignment.
        unsafe { self.inner.lock().allocate(layout) }.map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    /// Reallocates `ptr` from `old_size` to `new_size` preserving the minimum of both sizes.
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
            return self.alloc(0, align);
        }
        let Ok(old_layout) = Layout::from_size_align(old_size, align) else {
            return ptr::null_mut();
        };
        let Ok(new_layout) = Layout::from_size_align(new_size, align) else {
            return ptr::null_mut();
        };

        let mut guard = self.inner.lock();
        // SAFETY: Caller guarantees `ptr` is a live allocation from this `ModHeap` matching `old_layout`.
        if unsafe { guard.try_realloc_in_place(ptr, old_layout, new_size) } {
            return ptr;
        }
        // SAFETY: `new_layout` is non-zero and valid; `guard` holds exclusive lock on this `Talc`.
        let Some(new_ptr) = (unsafe { guard.allocate(new_layout) }) else {
            return ptr::null_mut();
        };
        let copy_len = old_size.min(new_size);
        // SAFETY: `ptr` is readable for `old_size` and `new_ptr` is newly allocated and non-overlapping.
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
        // SAFETY: Caller guarantees `ptr` is a live allocation matching `layout` from this `ModHeap`.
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

    #[allow(dead_code)]
    fn _binning_check() -> usize {
        talc::min_first_heap_size::<DefaultBinning>()
    }
}
