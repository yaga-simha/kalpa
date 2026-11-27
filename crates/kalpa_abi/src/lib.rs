#![no_std]
//! Frozen 13-slot C99/C11 narrow-waist ABI for Kalpa.
//!
//! See `CONTRACTS.md` at the workspace root for exact struct layouts, slot signatures,
//! and `CmdOpcode` discriminants.

/// ABI wire version (`0x0001_0000`).
pub const ABI_VERSION: u32 = 0x0001_0000;

/// Permanently frozen `KalpaHostApi` function-pointer slot count (`0..=12`).
pub const KALPA_HOST_API_SLOT_COUNT: usize = 13;
