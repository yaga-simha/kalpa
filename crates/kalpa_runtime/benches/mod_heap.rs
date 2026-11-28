#![allow(missing_docs)]
//! Criterion microbenchmarks for `ModHeap` (`talc` v5 `TalcLock`):
//! steady-state `alloc`/`realloc`/`dealloc` churn and O(1) bulk slab drop.

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_runtime::ffi::mod_heap::{DEFAULT_MOD_HEAP_LIMIT, ModHeap};

fn bench_mod_heap_alloc_free_churn(c: &mut Criterion) {
    let mut group = c.benchmark_group("mod_heap_alloc_free_churn");

    for &(size, align) in &[(64usize, 8usize), (256, 16), (4096, 16)] {
        let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
        // Pre-warm the initial 64 KiB backing slab so steady-state alloc/free is measured.
        let warm = heap.alloc(size, align);
        assert!(!warm.is_null());
        // SAFETY: `warm` was just allocated by `heap` with `(size, align)`.
        unsafe { heap.dealloc(warm, size, align) };

        group.bench_with_input(
            BenchmarkId::new("single_alloc_dealloc", size),
            &(size, align),
            |b, &(sz, al)| {
                b.iter(|| {
                    let p = heap.alloc(black_box(sz), black_box(al));
                    black_box(p);
                    // SAFETY: `p` was allocated above by `heap` with `(sz, al)` and is non-null
                    // because `DEFAULT_MOD_HEAP_LIMIT` (16 MiB) easily fits a single `sz <= 4096`.
                    unsafe { heap.dealloc(p, sz, al) };
                });
            },
        );
    }

    let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
    let mut ring = [std::ptr::null_mut::<u8>(); 256];
    group.bench_function("ring_256x256B_churn", |b| {
        b.iter(|| {
            for slot in &mut ring {
                *slot = heap.alloc(256, 16);
                black_box(*slot);
            }
            for slot in &mut ring {
                // SAFETY: Each `*slot` was allocated by `heap` with `(256, 16)` in the loop above.
                unsafe { heap.dealloc(*slot, 256, 16) };
                *slot = std::ptr::null_mut();
            }
        });
    });

    group.bench_function("alloc_realloc_dealloc_128_to_1024B", |b| {
        b.iter(|| {
            let p0 = heap.alloc(128, 16);
            // SAFETY: `p0` was just allocated by `heap` with `(128, 16)`.
            let p1 = unsafe { heap.realloc(p0, 128, 16, 1024) };
            black_box(p1);
            // SAFETY: `p1` is the live allocation returned by `heap.realloc(..., 1024)`.
            unsafe { heap.dealloc(p1, 1024, 16) };
        });
    });

    group.finish();
}

fn bench_mod_heap_o1_slab_drop(c: &mut Criterion) {
    let mut group = c.benchmark_group("mod_heap_o1_slab_drop");
    group.bench_function("drop_2MiB_across_1024_leaked_allocs", |b| {
        b.iter_batched(
            || {
                let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
                for _ in 0..1024 {
                    let p = heap.alloc(2048, 16);
                    black_box(p);
                }
                heap
            },
            |heap| {
                drop(black_box(heap));
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn bench_mod_heap_fragmentation_and_quota(c: &mut Criterion) {
    let mut group = c.benchmark_group("mod_heap_fragmentation_and_quota");

    // Multi-size fragmentation: allocate alternating 32/128/512/4096 B blocks, free odd slots,
    // refill gaps with mixed sizes, then free all remaining slots.
    let frag_heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
    let sizes = [32usize, 128, 512, 4096];
    let mut ptrs = [(std::ptr::null_mut::<u8>(), 0usize); 256];
    group.bench_function("multi_size_fragmentation_256", |b| {
        b.iter(|| {
            for (i, slot) in ptrs.iter_mut().enumerate() {
                let sz = sizes[i % sizes.len()];
                let p = frag_heap.alloc(black_box(sz), 16);
                black_box(p);
                *slot = (p, sz);
            }
            for i in (1..ptrs.len()).step_by(2) {
                let (p, sz) = ptrs[i];
                // SAFETY: `p` was allocated by `frag_heap` with `(sz, 16)` in the loop above.
                unsafe { frag_heap.dealloc(p, sz, 16) };
                let refill_sz = sizes[(i + 1) % sizes.len()];
                let p2 = frag_heap.alloc(black_box(refill_sz), 16);
                black_box(p2);
                ptrs[i] = (p2, refill_sz);
            }
            for slot in &mut ptrs {
                let (p, sz) = *slot;
                // SAFETY: Each live `p` in `ptrs` was allocated by `frag_heap` with `(sz, 16)`.
                unsafe { frag_heap.dealloc(p, sz, 16) };
                *slot = (std::ptr::null_mut(), 0);
            }
        });
    });

    // Quota-boundary rejection: saturate a 128 KiB heap so 64 KiB requests fail cleanly with null.
    let quota_heap = ModHeap::new(128 * 1024);
    let p_fill = quota_heap.alloc(48 * 1024, 16);
    assert!(!p_fill.is_null());
    let p_fill2 = quota_heap.alloc(48 * 1024, 16);
    assert!(!p_fill2.is_null());
    group.bench_function("quota_boundary_rejection_64kib", |b| {
        b.iter(|| {
            let rejected = quota_heap.alloc(black_box(64 * 1024), 16);
            assert!(rejected.is_null());
            black_box(rejected);
        });
    });
    // SAFETY: `p_fill` and `p_fill2` were allocated above from `quota_heap` with `(48 KiB, 16)`.
    unsafe {
        quota_heap.dealloc(p_fill, 48 * 1024, 16);
        quota_heap.dealloc(p_fill2, 48 * 1024, 16);
    }

    group.finish();
}

fn bench_native_global_alloc_vs_mod_heap(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_global_alloc_vs_mod_heap");

    for &(size, align) in &[(64usize, 8usize), (256, 16), (4096, 16)] {
        let layout = std::alloc::Layout::from_size_align(size, align).expect("valid layout");
        group.bench_with_input(
            BenchmarkId::new("native_single_alloc_dealloc", size),
            &layout,
            |b, &lo| {
                b.iter(|| {
                    // SAFETY: `lo` has non-zero size (`size >= 64`) and valid power-of-two alignment.
                    let p = unsafe { std::alloc::alloc(black_box(lo)) };
                    assert!(!p.is_null());
                    black_box(p);
                    // SAFETY: `p` was allocated above via `std::alloc::alloc` with identical `lo`.
                    unsafe { std::alloc::dealloc(p, lo) };
                });
            },
        );

        let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
        let warm = heap.alloc(size, align);
        assert!(!warm.is_null());
        // SAFETY: `warm` was just allocated by `heap` with `(size, align)`.
        unsafe { heap.dealloc(warm, size, align) };

        group.bench_with_input(
            BenchmarkId::new("mod_heap_single_alloc_dealloc", size),
            &(size, align),
            |b, &(sz, al)| {
                b.iter(|| {
                    let p = heap.alloc(black_box(sz), black_box(al));
                    black_box(p);
                    // SAFETY: `p` was allocated above by `heap` with `(sz, al)`.
                    unsafe { heap.dealloc(p, sz, al) };
                });
            },
        );
    }

    let layout_256 = std::alloc::Layout::from_size_align(256, 16).expect("valid layout");
    let mut native_ring = [std::ptr::null_mut::<u8>(); 256];
    group.bench_function("native_ring_256x256B_churn", |b| {
        b.iter(|| {
            for slot in &mut native_ring {
                // SAFETY: `layout_256` has non-zero size 256 and power-of-two align 16.
                *slot = unsafe { std::alloc::alloc(layout_256) };
                black_box(*slot);
            }
            for slot in &mut native_ring {
                // SAFETY: Each `*slot` was allocated by `std::alloc::alloc(layout_256)` above.
                unsafe { std::alloc::dealloc(*slot, layout_256) };
                *slot = std::ptr::null_mut();
            }
        });
    });

    let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
    let mut mod_ring = [std::ptr::null_mut::<u8>(); 256];
    group.bench_function("mod_heap_ring_256x256B_churn", |b| {
        b.iter(|| {
            for slot in &mut mod_ring {
                *slot = heap.alloc(256, 16);
                black_box(*slot);
            }
            for slot in &mut mod_ring {
                // SAFETY: Each `*slot` was allocated by `heap` with `(256, 16)` above.
                unsafe { heap.dealloc(*slot, 256, 16) };
                *slot = std::ptr::null_mut();
            }
        });
    });

    group.bench_function("native_drop_2MiB_1024_boxes", |b| {
        b.iter_batched(
            || {
                let mut boxes: Vec<Box<[u8; 2048]>> = Vec::with_capacity(1024);
                for _ in 0..1024 {
                    boxes.push(Box::new([0u8; 2048]));
                }
                boxes
            },
            |boxes| {
                drop(black_box(boxes));
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("mod_heap_o1_slab_drop_2MiB_1024_allocs", |b| {
        b.iter_batched(
            || {
                let heap = ModHeap::new(DEFAULT_MOD_HEAP_LIMIT);
                for _ in 0..1024 {
                    let p = heap.alloc(2048, 16);
                    black_box(p);
                }
                heap
            },
            |heap| {
                drop(black_box(heap));
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_mod_heap_alloc_free_churn,
    bench_mod_heap_o1_slab_drop,
    bench_mod_heap_fragmentation_and_quota,
    bench_native_global_alloc_vs_mod_heap
);
criterion_main!(benches);
