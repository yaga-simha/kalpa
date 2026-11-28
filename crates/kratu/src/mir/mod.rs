//! Mid-level Intermediate Representation (MIR) types, CST lowering, and 4 zero-magic ECS passes.
//!
//! # Intent
//! Provide a single, Bevy-independent, `#![forbid(unsafe_code)]` mid-level IR between semantic
//! analysis (`crate::sema`) and both codegen backends (`crate::jit` and `crate::transpile`),
//! carrying explicit POD layouts, `TempSlot` spawn trees, and ECS optimization metadata.
//!
//! # How It Delivers
//! - [`types`]: Frozen data model (`HostSchema`, `MirType`, `MirModule`, `MirQueryChain`,
//!   `MirSpawn`, `MirStmt`, `MirExpr`) shared across `sema`, `mir::lower`, `mir::passes`, `jit`,
//!   `transpile`, and `kalpa_runtime`.
//! - [`lower`]: Translates a type-checked `rowan` CST + `sema` side-tables into structured MIR
//!   (including desugaring single-query `fsm` declarations into a `#[repr(u8)]` component +
//!   fused transition system).
//! - [`passes`]: Runs an optional [`BuildProfile::Release`] pre-pass (stripping `.probe(...)`
//!   labels and [`MirStmt::DebugGizmo`]) followed by the **4 zero-magic ECS-native optimization
//!   passes** in strict order:
//!   1. **Chunk-Loop Fusion, Invariant Hoisting & Unified Slot 2 Push:** Fuses fluent query clauses into
//!      one contiguous chunk pass and enables Auto-`@par` (`FOR_EACH_PAR`) *only* on command- and
//!      message-free `.update`/`.count`/`.any` chains (`FOR_EACH_SEQ` otherwise).
//!   2. **Selective `Changed<T>` Marking + 63-Bit Dirty Mask:** Marks written columns in
//!      `MirSink::Update::selective_dirty_cols` (`0..=62`) and flags lazy `.entity(target)`
//!      writes (`lazy_mut`) so unmodified rows never bump Bevy change ticks or `summary_tick`.
//!   3. **Static `FilteredAccessSet` / `ParamSet` Inference & `?T` Hoisting:** Flags sequential
//!      conflicting queries with `needs_param_set` for Bevy `ParamSet` lowering on Rust graduation.
//!   4. **`spawn` / `insert` Batch Coalescing & `TempSlot` Indexing:** Coalesces child-free
//!      `for` spawn loops into [`MirStmt::SpawnBatch`] and assigns 1-based [`MirSpawn::temp_slot`]
//!      IDs for `children [...]` trees.
//!
//! # Constraints & Order of Operations
//! - `lower::lower_module` runs **only** after `sema` reports zero fatal errors.
//! - `passes::run_passes` executes Passes 1 -> 2 -> 3 -> 4 sequentially and re-synchronizes
//!   `MirSystem::queries` / `MirObserver::queries` after every pass so embedded and flat query
//!   views never diverge.
//!
//! # Outcomes
//! Both `cranelift-jit` and standalone Bevy Rust transpilation consume an already-optimized,
//! layout-verified [`MirModule`] with identical semantics.
//!
//! # Example
//! ```
//! let parsed = kratu::parse("module m;\ncomponent P { x: f32 = 0.0 }\nsys s { query(p: &mut P).update(|c| { c.p.x += 1.0; }); }\nschedule Update { s }\n");
//! let mir = kratu::analyze(&parsed, &kratu::HostSchema::default()).unwrap();
//! assert!(mir.systems[0].is_par); // Pass 1 auto-enabled FOR_EACH_PAR
//! ```

pub mod lower;
pub mod passes;
pub mod schema;
pub mod types;

pub use schema::standard_host_schema;
pub use types::*;
