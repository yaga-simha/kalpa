---
name: kalpa-profiling-and-perf
description: >-
  Guides CPU, allocation, frame-time, and JIT performance profiling in the kalpa
  workspace using [profile.profiling], Apple Instruments (xctrace), samply, lldb,
  opt-in hotpath (CPU/alloc/callgrind), Criterion microbenchmarks, and Linux
  Valgrind/Callgrind without polluting default dev builds or target/ size. Use
  whenever profiling, benchmarking, or debugging native/JIT performance in kalpa.
---

# Kalpa Profiling & Performance Tuning Runbook

All profiling tools are **zero-cost in default builds**: `hotpath` is behind opt-in Cargo features (`profiling`, `profiling-alloc`, `profiling-callgrind`), `criterion` lives strictly in `[dev-dependencies]` (zero `rayon`/`plotters` bloat), and native profilers use `[profile.profiling]`.

## 1. Platform Tool Matrix

| Platform | Primary CPU Profiler | Heap / Memory Profiler | Debugger (Native + JIT) |
|---|---|---|---|
| **macOS (Apple Silicon / Intel)** | **Apple Instruments** (`xcrun xctrace`) & **`samply`** | **Apple Instruments (Allocations)** & **`hotpath` (`--features profiling-alloc`)** | **`lldb`** |
| **Linux (x86_64 / arm64)** | **`samply`** / `perf` / **Valgrind Callgrind** | **Valgrind Massif/Memcheck** & **`hotpath` (`--features profiling-alloc`)** | **`lldb`** / `gdb` |

*(Note: Valgrind / Callgrind do not support modern Apple Silicon macOS—always use Apple Instruments `xctrace` or `samply` on macOS, and Valgrind/Callgrind on Linux.)*

## 2. Building With `[profile.profiling]` (Frame Pointers Preserved)
```bash
# Preserves symbols + frame pointers for accurate Apple Instruments, samply, and lldb stacks:
RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling -p sandbox
```

## 3. Native Profiling Commands

### Apple Instruments (macOS)
```bash
xcrun xctrace record \
  --template 'Time Profiler' \
  --output /tmp/kalpa_time.trace \
  --time-limit 15s \
  --launch -- ./target/profiling/sandbox
# Heap allocations trace:
xcrun xctrace record \
  --template 'Allocations' \
  --output /tmp/kalpa_alloc.trace \
  --time-limit 15s \
  --launch -- ./target/profiling/sandbox
```

### `samply` (macOS & Linux — Firefox Profiler UI)
```bash
samply record ./target/profiling/sandbox
```

### `lldb` (Inspecting Host Runtime, Rust Helper DLLs, and `cranelift-jit` Frames)
```bash
lldb -- ./target/profiling/sandbox
# Useful commands: `br set -n kalpa_runtime::ffi::...`, `bt`, `disassemble --pc`
```

### Linux Valgrind / Callgrind (Linux Hosts Only)
```bash
valgrind --tool=callgrind --dump-instr=yes --collect-jumps=yes ./target/profiling/sandbox
# Or with hotpath's Callgrind bridge:
cargo test --profile profiling -p kalpa_runtime --features profiling-callgrind
```

## 4. Opt-In `hotpath` Instrumentation & `Criterion` Microbenchmarks
- **Hotpath CPU / Allocation profiling (opt-in only!):**
  ```bash
  cargo test --profile profiling -p kalpa_runtime --features profiling
  cargo test --profile profiling -p kalpa_runtime --features profiling-alloc
  cargo test --profile profiling -p kratu --features profiling
  ```
- **Criterion Microbenchmarks (Key Kalpa KPIs):**
  Target only the 4 real hot paths when writing `benches/`:
  1. `for_each_chunk` (`FOR_EACH_PAR`) throughput (10k / 100k entities: JIT vs. Transpiled Rust vs. Native Bevy).
  2. `CmdBuf` encode + replay latency (single vs. `SpawnBatch` coalesced).
  3. `ModHeap` (`talc` v5) steady-state `alloc`/`realloc`/`dealloc` ns + O(1) slab drop latency.
  4. `kratu` parse + sema + MIR + `cranelift-jit` end-to-end hot-reload latency (target `<15 ms` for `<300`-line scripts).
  ```bash
  cargo bench -p kratu
  cargo bench -p kalpa_runtime
  ```
