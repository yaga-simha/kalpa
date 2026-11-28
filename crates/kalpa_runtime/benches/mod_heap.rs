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

criterion_group!(
    benches,
    bench_mod_heap_alloc_free_churn,
    bench_mod_heap_o1_slab_drop
);
criterion_main!(benches);
