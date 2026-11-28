//! Mid-level Intermediate Representation (MIR) types, CST lowering, and 4 zero-magic ECS passes.
//!
//! # Submodules
//! - [`types`]: Frozen data model (`HostSchema`, `MirType`, `MirModule`, `MirQueryChain`,
//!   `MirSpawn`, `MirStmt`, `MirExpr`) shared across `sema`, `mir::lower`, `mir::passes`, `jit`,
//!   Slice 3 `transpile`, and `kalpa_runtime`.
//! - [`lower`]: Translates a type-checked `rowan` CST + `sema` side tables into structured MIR
//!   (including desugaring single-query `fsm` declarations into a `#[repr(u8)]` component +
//!   fused transition system).
//! - [`passes`]: Runs an optional [`BuildProfile::Release`] pre-pass (`ReleaseStripper`, stripping
//!   `.probe(...)` labels and [`MirStmt::DebugGizmo`]) followed by the **4 zero-magic ECS-native
//!   optimization passes** in strict order:
//!   1. **Chunk-Loop Fusion, Invariant Hoisting & Unified Slot 2 Push:** Fuses fluent stages into
//!      one contiguous chunk pass and enables Auto-`@par` (`FOR_EACH_PAR`) *only* on command- and
//!      message-free `.update`/`.count`/`.any` chains (`FOR_EACH_SEQ` otherwise).
//!   2. **Selective `Changed<T>` Marking + 63-Bit Dirty Mask:** Marks written columns in
//!      [`MirSink::Update::selective_dirty_cols`] (`0..=62`) and flags lazy `.entity(target)`
//!      writes (`lazy_mut`) so unmodified rows never bump Bevy change ticks or `summary_tick`.
//!   3. **Static `FilteredAccessSet` / `ParamSet` Inference & `?T` Hoisting:** Flags sequential
//!      conflicting queries with `needs_param_set` for Bevy `ParamSet` lowering on Rust graduation.
//!   4. **`spawn` / `insert` Batch Coalescing & `TempSlot` Indexing:** Coalesces child-free
//!      `for` spawn loops into [`MirStmt::SpawnBatch`] and assigns 1-based [`MirSpawn::temp_slot`]
//!      IDs for `children [...]` trees.

pub mod lower;
pub mod passes;
pub mod types;

pub use types::*;
