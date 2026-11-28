//! Safe JIT module output types, error definitions, and C ABI leaf calling conventions.
//!
//! # Intent
//!
//! Define the safe public boundary returned by [`crate::compile_jit`] and the canonical C ABI
//! lowering contract ([`LeafCallConv`]) shared between Kratu JIT callers and host-resident
//! `extern "C"` pure leaf functions.
//!
//! # How It Delivers
//!
//! ## 1. Safe `CompiledKratuModule` Ownership Handoff
//! Because `crates/kratu` enforces `#![forbid(unsafe_code)]`, it **never** casts JIT code
//! pointers to function pointers (`transmute`) and **never** calls `JITModule::free_memory()`.
//! Instead, compilation and execution split cleanly across the crate boundary:
//!
//! ```text
//!   crates/kratu (100% safe)                   crates/kalpa_runtime/src/ffi/jit_loader.rs (quarantined unsafe)
//!   ────────────────────────                   ──────────────────────────────────────────────────────────────
//!   1. compile_jit(mir, host_api_syms)
//!        • builds Cranelift IR + finalized pages
//!        • drops Cranelift Context immediately
//!        • returns CompiledKratuModule ──────► 2. load_compiled_kratu(compiled, heap_limit)
//!                                                   • resolves init_func & system_funcs to fn ptrs
//!                                                   • invokes kalpa_module_init(api, load_ctx, ...)
//!                                                   • registers systems/observers in ModLifecycleFlush
//!                                                   • keeps jit_module alive until unload/hot-reload
//!                                                   • disarms systems -> calls unsafe { jit.free_memory() }
//! ```
//!
//! ## 2. Direct-Linked Leaf C ABI Calling Convention ([`LeafCallConv`])
//! Pure host/helper math leaves (`host_sinf`, `host_cosf`, `host_quat_from_euler`, `extern fn`)
//! are linked directly into the JIT symbol table (zero `libc`, zero Slot 11 overhead). To avoid
//! x86-64 SysV vs. AArch64 AAPCS struct-return ABI divergence, [`LeafCallConv::plan`] enforces:
//!
//! | Kratu `MirType` | Parameter ABI | Return ABI |
//! |---|---|---|
//! | `()` (`Unit`) | omitted | `LeafRetKind::Void` |
//! | `bool`, `u8`, `i8`, `enum`, `Option<bool\|enum>` | `LeafAbiScalar::I8` | `LeafRetKind::Scalar(I8)` |
//! | `u16`, `i16` | `LeafAbiScalar::I16` | `LeafRetKind::Scalar(I16)` |
//! | `u32`, `i32` | `LeafAbiScalar::I32` | `LeafRetKind::Scalar(I32)` |
//! | `u64`, `i64`, `Entity`, `usize`, `Option<Entity>` | `LeafAbiScalar::I64` | `LeafRetKind::Scalar(I64)` |
//! | `f32` / `f64` | `F32` / `F64` | `Scalar(F32)` / `Scalar(F64)` |
//! | `vec2`, `vec3`, `vec4`, `quat` | 2 / 3 / 4 scalar `F32` args | trailing `OutPtr` (`*mut [f32; N]`) + `void` |
//! | `mat4`, `InlineStr<N>`, `[T; N]`, `struct`, `PodOption<T>` | `*const u8` (`Ptr`) | trailing `OutPtr` (`*mut u8`) + `void` |
//!
//! # Constraints & Order of Operations
//!
//! - **Zero-heap:** Kratu JIT never calls `KalpaHostApi` Slots 7–10 (`ModHeap` / async tasks);
//!   log formatting uses a fixed stack buffer capped at [`JIT_STACK_LOG_CAP`] (`512 B`).
//! - **Zero-trap:** Cranelift `trap`/`trapz`/`trapnz` and unguarded integer `sdiv`/`udiv`/
//!   `srem`/`urem` are forbidden; division by zero, `MIN / -1`, and out-of-bounds array indexing
//!   log via Slot 12 and clamp/yield safe fallback values instead of crashing the Bevy host.
//! - **Fuel-bounded loops:** All bounded `for` loops across every nesting depth decrement a
//!   single register-held `loop_fuel` counter initialized to [`JIT_LOOP_FUEL`] (`65_536`).
//! - **Leaf argument flattening order:** Input `MirType` parameters are lowered left-to-right
//!   first (`Unit` omitted, `vec*`/`quat` expanded into scalar `F32`s, aggregates as `Ptr`),
//!   followed by the trailing `OutPtr` (`Ptr`) if the return type is non-scalar.
//!
//! # Outcomes
//!
//! Callers in `kalpa_runtime` receive an owned [`CompiledKratuModule`] + [`KratuModuleMeta`]
//! and a deterministic C ABI layout guaranteed to match host `extern "C"` leaf functions across
//! both x86-64 and AArch64.
//!
//! # Examples
//!
//! ```rust,ignore
//! use kratu::jit::{LeafAbiScalar, LeafCallConv, LeafRetKind};
//! use kratu::mir::MirType;
//!
//! // Before (Kratu signature): `extern fn math::quat_from_euler(v: vec3) -> quat;`
//! let conv = LeafCallConv::plan(&[MirType::Vec3], &MirType::Quat)?;
//!
//! // After (C ABI signature): `extern "C" fn(x: f32, y: f32, z: f32, out: *mut [f32; 4])`
//! assert_eq!(
//!     conv.abi_params,
//!     vec![LeafAbiScalar::F32, LeafAbiScalar::F32, LeafAbiScalar::F32, LeafAbiScalar::Ptr]
//! );
//! assert_eq!(conv.ret, LeafRetKind::OutPtr { size: 16, align: 16 });
//! ```

pub use crate::backend_types::{
    HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_LOOP_FUEL, JIT_STACK_LOG_CAP,
    KratuError, KratuModuleMeta, LeafAbiScalar, LeafCallConv, LeafRetKind,
};

/// Safe handle to an in-memory Cranelift JIT-compiled Kratu module.
///
/// Ownership of `jit_module` transfers to `kalpa_runtime` (`load_compiled_kratu`),
/// which extracts raw entry function pointers, runs `init_func`, and eventually disarms
/// systems and calls `unsafe { jit_module.free_memory() }` at `ModLifecycleFlush`.
pub struct CompiledKratuModule {
    /// Finalized Cranelift JIT module owning the executable memory pages.
    pub jit_module: cranelift_jit::JITModule,
    /// Cranelift function ID of `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
    pub init_func: cranelift_module::FuncId,
    /// Compiled `(name, FuncId)` entries for all local systems and observers.
    pub system_funcs: Vec<(String, cranelift_module::FuncId)>,
    /// Module metadata (name, imports, schema hashes, exported system/observer names).
    pub metadata: KratuModuleMeta,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::MirType;

    #[test]
    fn leaf_call_conv_matches_c_abi_signatures() {
        // host_sinf / host_cosf: extern "C" fn(f32) -> f32
        let trig = LeafCallConv::plan(&[MirType::F32], &MirType::F32).unwrap();
        assert_eq!(trig.abi_params, vec![LeafAbiScalar::F32]);
        assert_eq!(trig.ret, LeafRetKind::Scalar(LeafAbiScalar::F32));

        // host_quat_from_euler: extern "C" fn(x: f32, y: f32, z: f32, out_xyzw: *mut [f32; 4])
        let quat = LeafCallConv::plan(&[MirType::Vec3], &MirType::Quat).unwrap();
        assert_eq!(
            quat.abi_params,
            vec![
                LeafAbiScalar::F32,
                LeafAbiScalar::F32,
                LeafAbiScalar::F32,
                LeafAbiScalar::Ptr
            ]
        );
        assert_eq!(
            quat.ret,
            LeafRetKind::OutPtr {
                size: 16,
                align: 16
            }
        );

        // noise::fbm3(p: vec3, octaves: u32) -> f32
        let fbm = LeafCallConv::plan(&[MirType::Vec3, MirType::U32], &MirType::F32).unwrap();
        assert_eq!(
            fbm.abi_params,
            vec![
                LeafAbiScalar::F32,
                LeafAbiScalar::F32,
                LeafAbiScalar::F32,
                LeafAbiScalar::I32
            ]
        );
        assert_eq!(fbm.ret, LeafRetKind::Scalar(LeafAbiScalar::F32));
    }
}
