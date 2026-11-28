# Commit Benchmark & Coverage Report: `f9e0291`

- **Commit:** `f9e029101426472e5e04e9295f857f802d656171`
- **Title:** `test(kalpa_abi): expand ABI wire tests, C99 header parity, and zero-dep wire benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:27:02+05:30`
- **Changed Files (3 files, +1,788 insertions):**
  - `crates/kalpa_abi/Cargo.toml` (+4)
  - `crates/kalpa_abi/tests/wire_coverage.rs` (+1,404)
  - `crates/kalpa_abi/benches/abi_wire.rs` (+380)

## Test & Coverage Metrics (`cargo llvm-cov -p kalpa_abi --no-clean --summary-only`)

- **Tests:** `10` (`6` unit + `4` `formal`) -> **`20`** (`6` unit + `4` `formal` + `10` `wire_coverage`) + `5` doctests (`1` ignored).
- **Isolation Check:** `cargo tree -p kalpa_abi --depth 1` -> `kalpa_abi v0.1.0` (**0 external dependencies**, `#![no_std]` preserved).

| File | Regions (Before -> After) | Functions (Before -> After) | Lines (Before -> After) |
|---|---|---|---|
| `cmd.rs` | 97.48% -> **97.48%** (556, 14 missed) | 100.00% -> **100.00%** (34) | 99.37% -> **99.37%** (318, 2 missed) |
| `lib.rs` | 99.21% -> **100.00%** (382, 0 missed) | 94.12% -> **100.00%** (17) | 98.85% -> **100.00%** (261, 0 missed) |
| **TOTAL** | 98.19% -> **98.51%** (938, 14 missed) | 98.04% -> **100.00%** (51/51) | 99.14% -> **99.65%** (579, 2 missed) |

### Key New Invariants Tested (`tests/wire_coverage.rs`)
- Exhaustive `CmdOpcode::from_u8` sweep across all `0..=255` byte values.
- `CmdWriter` 16-byte alignment, exact-capacity fit, and transactional rollback across all 14 `KalpaCmd` opcodes (`Spawn` 0/1/N comps, `SpawnBatch` overflow/zero-count/zero-stride/length-mismatch, `Insert`, `Remove`, `Despawn`, `InsertRes`, `RemoveRes`, `SetState`, `Trigger`, `SendMsg`, `Observe`, `AddRelation`, `RemoveRelation`, `DebugGizmo`).
- `InlineStr<4/16/32/64/128>` (`Default`/`Eq`/`Hash`/`Debug`, 1/2/3/4-byte UTF-8 boundary truncation, embedded NUL, invalid interior UTF-8, `len > N` clamping) and `StrView` edge cases.
- **C99 header parity:** Parses `include/kalpa_abi.h` and verifies `KALPA_ABI_VERSION`, all 13 `KalpaHostApi` slots in exact order, opcodes `1..=14`, field type tags `0..=21`, flags, and `KALPA_STATIC_ASSERT` sizes match `src/lib.rs` and `src/cmd.rs`.

## Zero-Dependency Wire Benchmarks (`cargo bench -p kalpa_abi --bench abi_wire`)

Measured with `std::time::Instant` + `core::hint::black_box` (warmup=5, batches=50):

| Benchmark | min (ns) | median (ns) | mean (ns) | p95 (ns) | ops/sec | MiB/sec |
|---|---:|---:|---:|---:|---:|---:|
| `cmd_writer_spawn_batch_1000` | 588.96 | 635.32 | 668.74 | 768.96 | 1,495,346 | 34,317.03 |
| `cmd_writer_insert_1000` | 14,385.45 | 15,418.75 | 15,455.09 | 16,404.20 | 64,704 | 5,923.79 |
| `cmd_writer_mixed_frame_stream` | 9.35 | 9.45 | 9.76 | 10.98 | 102,431,370 | 4,577.29 |
| `cmd_frame_decode_walk_64kib` | 2.29 | 2.37 | 2.38 | 2.58 | 419,862,743 | 18,762.18 |
| `inline_str_64_ascii_trunc` | 3.81 | 3.90 | 3.94 | 4.18 | 253,623,725 | 15,479.96 |
| `inline_str_64_utf8_trunc` | 3.87 | 3.96 | 4.07 | 4.50 | 245,758,648 | 14,999.92 |
| `inline_str_128_as_str_valid` | 4.70 | 4.82 | 4.96 | 5.48 | 201,681,280 | 19,233.83 |
| `cmd_opcode_from_u8_sweep` | 0.33 | 0.33 | 0.33 | 0.34 | 3,003,507,816 | 2,864.37 |

## Reports & Suggestions
1. **Eliminate double-write in `RecordSlice::new` (`crates/kalpa_abi/src/cmd.rs:536`):** `RecordSlice::new` executes `buf.fill(0)` across the entire `total_bytes` slice before `copy_from_slice` overwrites the payload. For `SpawnBatch` (48 KiB+ payloads), zeroing only the 16-byte headers and the `<16 B` trailing alignment padding avoids a redundant `~48 KiB` memory write pass (~2x theoretical throughput boost on large batches).
2. **Verify 32-bit (`wasm32`) ABI layouts & C99 header compilation in CI:** Add a check compiling `kalpa_abi` for `--target wasm32-unknown-unknown` to exercise the `#[cfg(target_pointer_width = "32")]` `assert_abi_layouts!` block, plus `cc -std=c99 -Wall -Wextra -Werror -fsyntax-only crates/kalpa_abi/include/kalpa_abi.h`.
3. **2 remaining uncovered lines in `cmd.rs`:** Both are defensive overflow guards that are already structurally unreachable under valid inputs; `lib.rs` is at **100.00%** line/region/function coverage.
