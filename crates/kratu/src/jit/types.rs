//! Safe JIT module output types, error definitions, and frozen C ABI leaf calling conventions.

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

/// Safe handle to an in-memory Cranelift JIT-compiled Kratu module.
///
/// Ownership of `jit_module` transfers to `kalpa_runtime` (`load_compiled_kratu`),
/// which extracts function pointers and calls `free_memory()` during `ModLifecycleFlush`.
pub struct CompiledKratuModule {
    /// Finalized Cranelift JIT module owning the executable memory pages.
    pub jit_module: cranelift_jit::JITModule,
    /// Cranelift function ID of `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
    pub init_func: cranelift_module::FuncId,
    /// Compiled `(name, FuncId)` entries for systems and observers.
    pub system_funcs: Vec<(String, cranelift_module::FuncId)>,
    /// Module metadata (name, imports, schema hashes, symbols).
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
    /// Required host ABI or leaf symbol was missing from `host_api_syms`.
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
    /// 8-bit integer (`bool` / `u8` / `i8` / `enum`).
    I8,
    /// 16-bit integer.
    I16,
    /// 32-bit integer.
    I32,
    /// 64-bit integer (`u64` / `i64` / `Entity` / `usize`).
    I64,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// Target pointer (`*const u8` / `*mut u8`).
    Ptr,
}

/// Return passing strategy under [`LeafCallConv`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LeafRetKind {
    /// `-> ()`
    Void,
    /// Direct register scalar return.
    Scalar(LeafAbiScalar),
    /// Trailing out-pointer `*mut u8` / `*mut [f32; N]` final argument with `void` C return
    /// (avoids SysV vs. AArch64 struct-return ABI divergence for aggregates `>= 12 B` and `vec*`).
    OutPtr {
        /// Aggregate byte size.
        size: u32,
        /// Aggregate byte alignment.
        align: u32,
    },
}

/// Frozen C ABI lowering plan for direct-linked pure leaf `extern fn`s (`Seam 4`).
///
/// Rules:
/// - Primitives pass by value (`bool` -> `I8`, `Entity` -> `I64`).
/// - `vec2`/`vec3`/`vec4`/`quat` parameters flatten into 2/3/4 scalar `F32` arguments.
/// - Larger POD aggregates (`mat4`, `struct`, `array`, `InlineStr`) pass as `*const u8` (`Ptr`).
/// - Aggregate returns (including `vec2`/`vec3`/`vec4`/`quat`/`mat4`/structs) use a trailing
///   out-pointer parameter (`*mut u8` / `*mut [f32; N]`) and return `void`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafCallConv {
    /// Flattened C ABI parameter types (including any trailing out-pointer).
    pub abi_params: Vec<LeafAbiScalar>,
    /// C ABI return strategy.
    pub ret: LeafRetKind,
}

impl LeafCallConv {
    /// Computes the canonical C ABI calling convention for a Kratu `HostFnSig`.
    pub fn plan(params: &[MirType], ret: &MirType) -> Result<Self, KratuError> {
        let mut abi_params = Vec::new();
        for p in params {
            Self::push_param_scalars(p, &mut abi_params)?;
        }
        let ret_kind = Self::classify_return(ret)?;
        if matches!(ret_kind, LeafRetKind::OutPtr { .. }) {
            abi_params.push(LeafAbiScalar::Ptr);
        }
        Ok(Self {
            abi_params,
            ret: ret_kind,
        })
    }

    fn push_param_scalars(ty: &MirType, out: &mut Vec<LeafAbiScalar>) -> Result<(), KratuError> {
        match ty {
            MirType::Unit => {}
            MirType::Bool | MirType::U8 | MirType::I8 | MirType::Enum { .. } => {
                out.push(LeafAbiScalar::I8);
            }
            MirType::U16 | MirType::I16 => out.push(LeafAbiScalar::I16),
            MirType::U32 | MirType::I32 => out.push(LeafAbiScalar::I32),
            MirType::U64 | MirType::I64 | MirType::Entity | MirType::Usize => {
                out.push(LeafAbiScalar::I64);
            }
            MirType::F32 => out.push(LeafAbiScalar::F32),
            MirType::F64 => out.push(LeafAbiScalar::F64),
            MirType::Vec2 => out.extend([LeafAbiScalar::F32; 2]),
            MirType::Vec3 => out.extend([LeafAbiScalar::F32; 3]),
            MirType::Vec4 | MirType::Quat => out.extend([LeafAbiScalar::F32; 4]),
            MirType::Mat4
            | MirType::InlineStr(_)
            | MirType::Array(_, _)
            | MirType::Struct { .. } => out.push(LeafAbiScalar::Ptr),
            MirType::Option(inner) => match MirType::option_niche_layout(inner) {
                OptionLayout::EntityNiche => out.push(LeafAbiScalar::I64),
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => out.push(LeafAbiScalar::I8),
                OptionLayout::PodTag { .. } => out.push(LeafAbiScalar::Ptr),
            },
        }
        Ok(())
    }

    fn classify_return(ret: &MirType) -> Result<LeafRetKind, KratuError> {
        Ok(match ret {
            MirType::Unit => LeafRetKind::Void,
            MirType::Bool | MirType::U8 | MirType::I8 | MirType::Enum { .. } => {
                LeafRetKind::Scalar(LeafAbiScalar::I8)
            }
            MirType::U16 | MirType::I16 => LeafRetKind::Scalar(LeafAbiScalar::I16),
            MirType::U32 | MirType::I32 => LeafRetKind::Scalar(LeafAbiScalar::I32),
            MirType::U64 | MirType::I64 | MirType::Entity | MirType::Usize => {
                LeafRetKind::Scalar(LeafAbiScalar::I64)
            }
            MirType::F32 => LeafRetKind::Scalar(LeafAbiScalar::F32),
            MirType::F64 => LeafRetKind::Scalar(LeafAbiScalar::F64),
            MirType::Option(inner) => match MirType::option_niche_layout(inner) {
                OptionLayout::EntityNiche => LeafRetKind::Scalar(LeafAbiScalar::I64),
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                    LeafRetKind::Scalar(LeafAbiScalar::I8)
                }
                OptionLayout::PodTag { size, align, .. } => LeafRetKind::OutPtr { size, align },
            },
            MirType::Vec2
            | MirType::Vec3
            | MirType::Vec4
            | MirType::Quat
            | MirType::Mat4
            | MirType::InlineStr(_)
            | MirType::Array(_, _)
            | MirType::Struct { .. } => {
                let (size, align) = ret.layout();
                LeafRetKind::OutPtr { size, align }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_call_conv_matches_seam4_signatures() {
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
