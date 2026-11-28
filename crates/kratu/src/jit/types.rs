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

use crate::mir::{MirType, OptionLayout};

/// Direct-linked host pure leaf symbol for single-precision sine (`extern "C" fn(f32) -> f32`).
pub const HOST_SINF_SYM: &str = "host_sinf";

/// Direct-linked host pure leaf symbol for single-precision cosine (`extern "C" fn(f32) -> f32`).
pub const HOST_COSF_SYM: &str = "host_cosf";

/// Direct-linked host pure leaf symbol for XYZ Euler-to-quaternion conversion
/// (`extern "C" fn(x: f32, y: f32, z: f32, out_xyzw: *mut [f32; 4])`).
pub const HOST_QUAT_FROM_EULER_SYM: &str = "host_quat_from_euler";

/// Default per-invocation loop fuel across all bounded `for` loop nesting depths.
///
/// Shared in one register across nested loops so a malformed script with `for i in 0..1000 { for j in 0..1000 { ... } }`
/// cleanly breaks out and logs an error rather than stalling the frame.
pub const JIT_LOOP_FUEL: u32 = 65_536;

/// Maximum stack log scratch buffer size in bytes (Darwin stack-probe safe, zero-heap).
///
/// Log messages longer than 512 bytes truncate cleanly on UTF-8 boundaries before calling Slot 12.
pub const JIT_STACK_LOG_CAP: usize = 512;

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

/// Lightweight metadata describing a JIT-compiled Kratu module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KratuModuleMeta {
    /// Canonical module name (e.g. `"sandbox::cube"`).
    pub name: String,
    /// Imported module paths (`use ...;`).
    pub imports: Vec<String>,
    /// Declared/imported component `(name, schema_hash)` pairs.
    pub component_hashes: Vec<(String, u64)>,
    /// Declared/imported resource `(name, schema_hash)` pairs.
    pub resource_hashes: Vec<(String, u64)>,
    /// Scheduled system names.
    pub system_names: Vec<String>,
    /// Observer names.
    pub observer_names: Vec<String>,
}

/// Errors returned by [`crate::compile_jit`] and [`crate::transpile_rust`].
#[derive(Debug, thiserror::Error)]
pub enum KratuError {
    /// Required host ABI or direct-linked leaf symbol was missing from `host_api_syms`.
    #[error("missing host symbol `{0}`")]
    MissingHostSymbol(String),
    /// Cranelift JIT ISA or builder initialization failed.
    #[error("JIT initialization failed: {0}")]
    JitInit(String),
    /// Cranelift module declaration or definition error.
    #[error("Cranelift module error: {0}")]
    Module(#[from] Box<cranelift_module::ModuleError>),
    /// Cranelift IR verification or compilation error.
    #[error("Cranelift codegen error: {0}")]
    Codegen(String),
    /// MIR construct unsupported by the target backend.
    #[error("unsupported construct: {0}")]
    Unsupported(String),
}

impl From<cranelift_module::ModuleError> for KratuError {
    fn from(err: cranelift_module::ModuleError) -> Self {
        Self::Module(Box::new(err))
    }
}

/// Scalar C ABI machine type used in direct-linked pure leaf calling conventions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LeafAbiScalar {
    /// 8-bit integer (`bool` / `u8` / `i8` / `enum` / `Option<bool>` / `Option<enum>`).
    I8,
    /// 16-bit integer (`u16` / `i16`).
    I16,
    /// 32-bit integer (`u32` / `i32`).
    I32,
    /// 64-bit integer (`u64` / `i64` / `Entity` / `usize` / `Option<Entity>`).
    I64,
    /// 32-bit IEEE-754 float (`f32` or flattened `vec*`/`quat` lane).
    F32,
    /// 64-bit IEEE-754 float (`f64`).
    F64,
    /// Target machine pointer (`*const u8` aggregate input or `*mut u8` trailing out-pointer).
    Ptr,
}

/// Return passing strategy under [`LeafCallConv`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LeafRetKind {
    /// `-> ()` (C `void` return).
    Void,
    /// Direct register scalar return.
    Scalar(LeafAbiScalar),
    /// Trailing out-pointer `*mut u8` / `*mut [f32; N]` final argument with `void` C return
    /// (avoids SysV x86-64 vs. AArch64 struct-return ABI divergence for aggregates and `vec*`).
    OutPtr {
        /// Aggregate byte size.
        size: u32,
        /// Aggregate byte alignment.
        align: u32,
    },
}

/// C ABI lowering plan for direct-linked pure leaf `extern fn`s.
///
/// See the module-level table for the exact Kratu [`MirType`] -> C ABI mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafCallConv {
    /// Flattened C ABI parameter types (including any trailing out-pointer).
    pub abi_params: Vec<LeafAbiScalar>,
    /// C ABI return strategy.
    pub ret: LeafRetKind,
}

/// Internal classification unifying parameter and return lowering across one exhaustive match.
#[derive(Copy, Clone)]
enum AbiShape {
    Void,
    Scalar(LeafAbiScalar),
    FloatLanes { count: usize, size: u32, align: u32 },
    Aggregate { size: u32, align: u32 },
}

impl LeafCallConv {
    /// Computes the canonical C ABI leaf calling convention for a Kratu `HostFnSig`.
    ///
    /// # Intent
    ///
    /// Produce a platform-neutral C signature shared verbatim by Cranelift leaf call-site
    /// emitters (`eval_extern_call` / `require_leaf_func`) and host-side `extern "C"` leaf
    /// functions.
    ///
    /// # How It Delivers
    ///
    /// Classifies every parameter and the return type via [`MirType`] layout rules: `vec2`/`vec3`/
    /// `vec4`/`quat` arguments flatten into 2/3/4 `F32` arguments, other aggregates pass by
    /// `*const u8` pointer, and any non-scalar return appends a trailing `*mut u8` `OutPtr`.
    ///
    /// # Constraints & Order of Operations
    ///
    /// - Input parameters appear in left-to-right declaration order (`Unit` omitted).
    /// - When [`LeafCallConv::ret`] is [`LeafRetKind::OutPtr`], the caller allocates a stack
    ///   buffer of `(size, align)` bytes and passes it as the **final** argument.
    ///
    /// # Outcomes
    ///
    /// Returns a [`LeafCallConv`] whose `abi_params` and `ret` can be mapped 1:1 to Cranelift IR
    /// parameter/return types.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let conv = LeafCallConv::plan(&[MirType::Vec3, MirType::U32], &MirType::F32)?;
    /// assert_eq!(conv.ret, LeafRetKind::Scalar(LeafAbiScalar::F32));
    /// ```
    pub fn plan(params: &[MirType], ret: &MirType) -> Result<Self, KratuError> {
        let mut abi_params = Vec::new();
        for p in params {
            match Self::classify(p) {
                AbiShape::Void => {}
                AbiShape::Scalar(s) => abi_params.push(s),
                AbiShape::FloatLanes { count, .. } => {
                    abi_params.extend(core::iter::repeat_n(LeafAbiScalar::F32, count));
                }
                AbiShape::Aggregate { .. } => abi_params.push(LeafAbiScalar::Ptr),
            }
        }
        let ret_kind = match Self::classify(ret) {
            AbiShape::Void => LeafRetKind::Void,
            AbiShape::Scalar(s) => LeafRetKind::Scalar(s),
            AbiShape::FloatLanes { size, align, .. } | AbiShape::Aggregate { size, align } => {
                LeafRetKind::OutPtr { size, align }
            }
        };
        if matches!(ret_kind, LeafRetKind::OutPtr { .. }) {
            abi_params.push(LeafAbiScalar::Ptr);
        }
        Ok(Self {
            abi_params,
            ret: ret_kind,
        })
    }

    fn classify(ty: &MirType) -> AbiShape {
        match ty {
            MirType::Unit => AbiShape::Void,
            MirType::Bool | MirType::U8 | MirType::I8 | MirType::Enum { .. } => {
                AbiShape::Scalar(LeafAbiScalar::I8)
            }
            MirType::U16 | MirType::I16 => AbiShape::Scalar(LeafAbiScalar::I16),
            MirType::U32 | MirType::I32 => AbiShape::Scalar(LeafAbiScalar::I32),
            MirType::U64 | MirType::I64 | MirType::Entity | MirType::Usize => {
                AbiShape::Scalar(LeafAbiScalar::I64)
            }
            MirType::F32 => AbiShape::Scalar(LeafAbiScalar::F32),
            MirType::F64 => AbiShape::Scalar(LeafAbiScalar::F64),
            MirType::Vec2 => AbiShape::FloatLanes {
                count: 2,
                size: 8,
                align: 4,
            },
            MirType::Vec3 => AbiShape::FloatLanes {
                count: 3,
                size: 12,
                align: 4,
            },
            MirType::Vec4 | MirType::Quat => AbiShape::FloatLanes {
                count: 4,
                size: 16,
                align: 16,
            },
            MirType::Option(inner) => match MirType::option_niche_layout(inner) {
                OptionLayout::EntityNiche => AbiShape::Scalar(LeafAbiScalar::I64),
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                    AbiShape::Scalar(LeafAbiScalar::I8)
                }
                OptionLayout::PodTag { size, align, .. } => AbiShape::Aggregate { size, align },
            },
            MirType::Mat4
            | MirType::InlineStr(_)
            | MirType::Array(_, _)
            | MirType::Struct { .. } => {
                let (size, align) = ty.layout();
                AbiShape::Aggregate { size, align }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
