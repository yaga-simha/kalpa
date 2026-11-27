#![deny(unsafe_code)]
//! Kalpa Bevy host runtime.
//!
//! All `unsafe` code is strictly quarantined inside `src/ffi/` (Slice 1+).
//! All other modules MUST enforce `#![forbid(unsafe_code)]`.

/// Quarantined FFI boundary (`ChunkView`, `CmdBuf`, `ModHeap`, `libloading`, `JITModule` lifecycle).
pub mod ffi {}
