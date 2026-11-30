//! Target-independent compiler output metadata, error types, and C ABI leaf conventions.
//!
//! Shared across [`crate::jit`] (native desktop), [`crate::wasm`] (browser `wasm32`), and
//! [`crate::transpile`] (standalone Bevy Rust) so `crates/kratu` compiles identically on both
//! native and `wasm32-unknown-unknown` hosts with `#![forbid(unsafe_code)]` and zero `bevy*` deps.

use crate::mir::{MirType, OptionLayout};

/// Direct-linked host pure leaf symbol for single-precision sine (`extern "C" fn(f32) -> f32`).
pub const HOST_SINF_SYM: &str = "host_sinf";

/// Direct-linked host pure leaf symbol for single-precision cosine (`extern "C" fn(f32) -> f32`).
pub const HOST_COSF_SYM: &str = "host_cosf";

/// Direct-linked host pure leaf symbol for XYZ Euler-to-quaternion conversion
/// (`extern "C" fn(x: f32, y: f32, z: f32, out_xyzw: *mut [f32; 4])`).
pub const HOST_QUAT_FROM_EULER_SYM: &str = "host_quat_from_euler";

/// Default per-invocation loop fuel across all bounded `for` loop nesting depths.
pub const JIT_LOOP_FUEL: u32 = 65_536;

/// Maximum stack log scratch buffer size in bytes (Darwin stack-probe safe, zero-heap).
pub const JIT_STACK_LOG_CAP: usize = 512;

/// Safe handle to a compiled `dylink.0`-compatible WebAssembly module emitted by [`crate::compile_wasm`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledKratuWasm {
    /// Complete binary `.wasm` module ready for `WebAssembly.Module` + `WebAssembly.Instance`.
    pub wasm_bytes: Vec<u8>,
    /// Static linear-memory data byte size required for `__memory_base` arena reservation.
    pub data_size: u32,
    /// Number of indirect function table slots required at `__table_base`.
    pub table_size: u32,
    /// Module metadata (name, imports, schema hashes, exported system/observer names).
    pub metadata: KratuModuleMeta,
}

/// Lightweight metadata describing a compiled Kratu module.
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

/// Errors returned by [`crate::compile_jit`], [`crate::compile_wasm`], and [`crate::transpile_rust`].
#[derive(Debug, thiserror::Error)]
pub enum KratuError {
    /// Required host ABI or direct-linked leaf symbol was missing from `host_api_syms`.
    #[error("missing host symbol `{0}`")]
    MissingHostSymbol(String),
    /// JIT or WASM backend initialization failed.
    #[error("JIT initialization failed: {0}")]
    JitInit(String),
    /// Cranelift module declaration or definition error.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("Cranelift module error: {0}")]
    Module(#[from] Box<cranelift_module::ModuleError>),
    /// Backend IR verification or compilation error.
    #[error("codegen error: {0}")]
    Codegen(String),
    /// MIR construct unsupported by the target backend.
    #[error("unsupported construct: {0}")]
    Unsupported(String),
}

#[cfg(not(target_arch = "wasm32"))]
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
    /// Trailing out-pointer `*mut u8` / `*mut [f32; N]` final argument with `void` C return.
    OutPtr {
        /// Aggregate byte size.
        size: u32,
        /// Aggregate byte alignment.
        align: u32,
    },
}

/// C ABI lowering plan for direct-linked pure leaf `extern fn`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafCallConv {
    /// Flattened C ABI parameter types (including any trailing out-pointer).
    pub abi_params: Vec<LeafAbiScalar>,
    /// C ABI return strategy.
    pub ret: LeafRetKind,
}

#[derive(Copy, Clone)]
enum AbiShape {
    Void,
    Scalar(LeafAbiScalar),
    FloatLanes { count: usize, size: u32, align: u32 },
    Aggregate { size: u32, align: u32 },
}

impl LeafCallConv {
    /// Computes the canonical C ABI leaf calling convention for a Kratu `HostFnSig`.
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
            MirType::U64
            | MirType::I64
            | MirType::Entity
            | MirType::Usize
            | MirType::OpaqueResource(_) => AbiShape::Scalar(LeafAbiScalar::I64),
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
                OptionLayout::PodTag { size, align, .. }
                | OptionLayout::TaggedEnumNiche { size, align } => {
                    AbiShape::Aggregate { size, align }
                }
            },
            MirType::Mat4
            | MirType::InlineStr(_)
            | MirType::Array(_, _)
            | MirType::Tuple(_)
            | MirType::Struct { .. }
            | MirType::TaggedEnum { .. } => {
                let (size, align) = ty.layout();
                AbiShape::Aggregate { size, align }
            }
        }
    }
}
