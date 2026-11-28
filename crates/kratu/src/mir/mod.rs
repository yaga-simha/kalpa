//! Mid-level Intermediate Representation (MIR) types, lowering, and 4 zero-magic ECS passes.

pub mod lower;
pub mod passes;
pub mod types;

pub use types::*;
