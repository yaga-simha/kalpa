# Crate Rules: `kalpa_abi`

- **Policy:** `#![no_std]`, **zero external dependencies** (not even `std` or `bevy*`).
- **Frozen Surface:** `KalpaHostApi` MUST have **exactly 13 slots (`0..=12`)** matching [`CONTRACTS.md §1`](../../CONTRACTS.md). Never add a 14th slot.
- **Hardware-Verified Wire Layouts (Zero Implicit Padding):**
  - `ColView` = **32 B** (`added_ticks` + `changed_ticks`), `ChunkView` = **64 B** (`col_count <= 63`, `ChunkCallbackFn -> u64` bits `0..=62` dirty mask + bit `63` `CHUNK_STOP` across Slot 2 `for_each_chunk`).
  - `FieldDesc` = **40 B** (`type_hash: u64` + `0..=21` `type_tag`), `ComponentDesc` = **64 B** (`default_bytes` + `required_comps`), `StateDesc` = **48 B**, `SystemDesc` = **128 B** (`schedule_state_*` + `when_state_*` + `ResourceAccessDesc`), `ObserverDesc` = **64 B**, `ModuleDesc` = **88 B**, `KalpaHostApi` = **112 B** (64-bit); `QueryDesc` (**16 B**) supports `QUERY_KIND_ECS` and `QUERY_KIND_MESSAGE`.
  - `CmdBuf` (**24 B**), 16 B `CmdHeader`, 16 B `CmdCompHeader`, and component payloads MUST stay **16-byte aligned** (`TempSlot` parent/target refs, pointer-free `observer_idx`).
  - `TransformLayout` (**24 B**) exposes host `#[repr(Rust)]` `Transform` offsets via Slot 4; NEVER hardcode a C99 `struct Transform` in `include/kalpa_abi.h`.
- **C99/C11 Parity:** Every wire struct MUST be `#[repr(C)]` or `#[repr(transparent)]` with zero implicit padding, `const` `size_of`/`offset_of!`/`align_of` assertions, and matching `include/kalpa_abi.h`.
- **Safety:** Document `# Safety` on all `extern "C"` function pointer typedefs; no `panic!`/`unwrap`.
- **Fast Verification:** `cargo test -p kalpa_abi && cargo clippy -p kalpa_abi --lib --tests -- -D warnings`.
