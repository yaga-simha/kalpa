//! Quarantined Cranelift `JITModule` loader, direct-linked pure leaf symbols, and [`HostSchema`] builder.
//!
//! # Intent
//!
//! Connect the Bevy-free `kratu` compiler (`crates/kratu`) to a live Bevy `World` when the
//! `kratu-jit` feature is active—exposing built-in component/resource layouts, direct-linked pure
//! math symbols, and safe JIT memory management.
//!
//! # How It Delivers
//!
//! ```text
//!  .kratu source
//!     ├── kratu::parse(source)
//!     ├── kratu::analyze(&parsed, &build_host_schema(world))  <-- built-in layouts & defaults
//!     ├── kratu::compile_jit(&mir, &host_api_syms())          <-- 13 ABI slots + 3 pure math leaves
//!     └── load_compiled_kratu_impl(world, compiled, limit)    <-- run_module_init_and_commit(...)
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Direct-linked pure leaf symbols (`host_sinf`, `host_cosf`, `host_quat_from_euler`):**
//!   Linked directly into Cranelift's symbol table with zero `libc` dependency and zero Slot 11
//!   dispatch overhead.
//! - **Deterministic zero-padded `default_bytes` (`DefaultBuf`):** `HostTypeSchema.default_bytes`
//!   is embedded into JIT read-only data. Writing each field explicitly into a zero-initialized
//!   buffer guarantees deterministic padding bytes and never reads uninitialized Rust struct padding.
//! - **Quarantined `JITModule` ownership:** Uncommitted modules are freed via
//!   `discard_compiled_kratu`; committed modules are owned by `ModuleBackend::Jit` and freed
//!   strictly at `ModLifecycleFlush` after disarming systems and dropping `ModHeap`.
//!
//! # Outcomes
//!
//! `.kratu` scripts compile and link directly against Bevy's exact runtime `Transform` offsets
//! (`offset_of!`) and `kalpa_sync` POD schemas with zero `unsafe` outside this file.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - `host_quat_from_euler` writes `[f32; 4]` across a raw `extern "C"` out-pointer.
//! - Transmuting Cranelift's finalized `init_func` code pointer to [`ModuleInitFn`].
//! - Calling `cranelift_jit::JITModule::free_memory()` on uncommitted JIT modules.
//!
//! # Examples
//!
//! ```rust,ignore
//! let schema = build_host_schema(world);
//! let syms = host_api_syms();
//! let compiled = kratu::compile_jit(&mir, &syms)?;
//! let mod_id = world.load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)?;
//! ```

use core::mem::{align_of, offset_of, size_of};
#[cfg(not(target_arch = "wasm32"))]
use core::ptr;
use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use bevy::math::{EulerRot, Quat};
use bevy::prelude::{ChildOf, GlobalTransform, Transform, World};
#[cfg(not(target_arch = "wasm32"))]
use kalpa_abi::KalpaResult;
use kalpa_abi::TransformLayout;
use kratu::backend_types::HOST_QUAT_FROM_EULER_SYM;
#[cfg(not(target_arch = "wasm32"))]
use kratu::backend_types::{HOST_COSF_SYM, HOST_SINF_SYM};
use kratu::mir::MirType;
use kratu::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema};

#[cfg(not(target_arch = "wasm32"))]
use super::ModuleInitFn;
#[cfg(not(target_arch = "wasm32"))]
use super::host_api::HOST_API;
#[cfg(not(target_arch = "wasm32"))]
use super::lifecycle_ffi::{ModuleBackend, is_lifecycle_safe_now, run_module_init_and_commit};
#[cfg(not(target_arch = "wasm32"))]
use crate::types::ModLoadError;
use crate::types::{
    EntityName, FrameTime, InputSnapshot, KalpaDespawnOnExit, KratuLoadError, ModId,
    TransformLayoutRes,
};
use crate::{CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceParams};

const _: () = {
    assert!(size_of::<ChildOf>() == 8 && align_of::<ChildOf>() == 8);
    assert!(size_of::<TransformLayout>() == 24 && align_of::<TransformLayout>() == 4);
};

// ---------------------------------------------------------------------------
// Direct-Linked Pure Host Leaf Functions & Cranelift Symbol Table
// ---------------------------------------------------------------------------

/// Direct-linked pure leaf computing `f32::sin` without `libc`.
#[cfg(not(target_arch = "wasm32"))]
extern "C" fn host_sinf(x: f32) -> f32 {
    x.sin()
}

/// Direct-linked pure leaf computing `f32::cos` without `libc`.
#[cfg(not(target_arch = "wasm32"))]
extern "C" fn host_cosf(x: f32) -> f32 {
    x.cos()
}

/// Direct-linked pure leaf converting XYZ Euler angles (radians) into an `[x, y, z, w]` quaternion.
///
/// # Safety
/// - `out_xyzw` MUST be null (no-op) or writable for `[f32; 4]`.
#[cfg(not(target_arch = "wasm32"))]
unsafe extern "C" fn host_quat_from_euler(x: f32, y: f32, z: f32, out_xyzw: *mut [f32; 4]) {
    if out_xyzw.is_null() {
        return;
    }
    let arr = Quat::from_euler(EulerRot::XYZ, x, y, z).to_array();
    // SAFETY: Checked non-null; caller guarantees `out_xyzw` is writable for `[f32; 4]`.
    unsafe { ptr::write_unaligned(out_xyzw, arr) };
}

/// Returns the frozen 13 `HOST_API` slot symbols plus direct-linked pure host leaf symbols (zero `libc`).
#[cfg(not(target_arch = "wasm32"))]
pub fn host_api_syms() -> Vec<(&'static str, *const u8)> {
    let mut syms = vec![
        (HOST_SINF_SYM, host_sinf as *const u8),
        (HOST_COSF_SYM, host_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, host_quat_from_euler as *const u8),
    ];

    macro_rules! push_slots {
        ($($name:literal => $slot:expr),* $(,)?) => {
            $(
                if let Some(f) = $slot {
                    syms.push(($name, f as *const u8));
                }
            )*
        };
    }

    push_slots!(
        "kalpa_slot_register_module" => HOST_API.register_module,
        "kalpa_slot_resolve_handle" => HOST_API.resolve_handle,
        "kalpa_slot_for_each_chunk" => HOST_API.for_each_chunk,
        "kalpa_slot_iter_next_chunk" => HOST_API.iter_next_chunk,
        "kalpa_slot_res_ptr" => HOST_API.res_ptr,
        "kalpa_slot_entity_get" => HOST_API.entity_get,
        "kalpa_slot_cmd_flush_or_grow" => HOST_API.cmd_flush_or_grow,
        "kalpa_slot_mem_alloc" => HOST_API.mem_alloc,
        "kalpa_slot_mem_realloc" => HOST_API.mem_realloc,
        "kalpa_slot_mem_dealloc" => HOST_API.mem_dealloc,
        "kalpa_slot_spawn_task" => HOST_API.spawn_task,
        "kalpa_slot_call_exported" => HOST_API.call_exported,
        "kalpa_slot_log_or_fault" => HOST_API.log_or_fault,
    );

    syms
}

// ---------------------------------------------------------------------------
// Deterministic Zero-Padded Default-Byte Builder & HostSchema Table
// ---------------------------------------------------------------------------

/// Safe builder for deterministic, zero-padded `HostTypeSchema.default_bytes` payloads.
struct DefaultBuf(Vec<u8>);

impl DefaultBuf {
    /// Allocates a zeroed buffer of `size_of::<T>()` bytes.
    fn zeroed<T>() -> Self {
        Self(vec![0u8; size_of::<T>()])
    }

    /// Writes `src` at `offset` if within bounds.
    fn put_bytes(&mut self, offset: usize, src: &[u8]) {
        if let Some(end) = offset.checked_add(src.len())
            && end <= self.0.len()
        {
            self.0[offset..end].copy_from_slice(src);
        }
    }

    /// Writes a single `u8` field at `offset`.
    fn put_u8(&mut self, offset: usize, v: u8) {
        self.put_bytes(offset, &[v]);
    }

    /// Writes a native-endian `u32` field at `offset`.
    fn put_u32(&mut self, offset: usize, v: u32) {
        self.put_bytes(offset, &v.to_ne_bytes());
    }

    /// Writes a native-endian `f32` field at `offset`.
    fn put_f32(&mut self, offset: usize, v: f32) {
        self.put_bytes(offset, &v.to_ne_bytes());
    }

    /// Writes a contiguous `[f32]` array starting at `offset`.
    fn put_f32s(&mut self, offset: usize, vals: &[f32]) {
        for (i, v) in vals.iter().enumerate() {
            self.put_f32(offset + i * 4, *v);
        }
    }

    /// Consumes the builder and returns the deterministic default byte vector.
    fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

/// Builds zero-padded default bytes matching `Transform::IDENTITY`.
fn transform_default_bytes() -> Vec<u8> {
    let mut b = DefaultBuf::zeroed::<Transform>();
    b.put_f32s(
        offset_of!(Transform, translation),
        &Transform::IDENTITY.translation.to_array(),
    );
    b.put_f32s(
        offset_of!(Transform, rotation),
        &Transform::IDENTITY.rotation.to_array(),
    );
    b.put_f32s(
        offset_of!(Transform, scale),
        &Transform::IDENTITY.scale.to_array(),
    );
    b.into_bytes()
}

/// Builds zero-padded default bytes matching `SurfaceParams::default()`.
fn surface_params_default_bytes() -> Vec<u8> {
    let sp = SurfaceParams::default();
    let mut b = DefaultBuf::zeroed::<SurfaceParams>();
    b.put_f32s(offset_of!(SurfaceParams, base_color), &sp.base_color);
    b.put_f32s(offset_of!(SurfaceParams, emissive), &sp.emissive);
    b.put_f32(offset_of!(SurfaceParams, metallic), sp.metallic);
    b.put_f32(offset_of!(SurfaceParams, roughness), sp.roughness);
    b.put_u8(offset_of!(SurfaceParams, unlit), sp.unlit);
    b.put_u8(offset_of!(SurfaceParams, alpha_mode), sp.alpha_mode);
    b.put_u8(offset_of!(SurfaceParams, cull_mode), sp.cull_mode);
    b.put_u32(offset_of!(SurfaceParams, shader_defs), sp.shader_defs);
    b.into_bytes()
}

/// Builds zero-padded default bytes matching `LightParams::default()`.
fn light_params_default_bytes() -> Vec<u8> {
    let lp = LightParams::default();
    let mut b = DefaultBuf::zeroed::<LightParams>();
    b.put_f32s(offset_of!(LightParams, color), &lp.color);
    b.put_f32(offset_of!(LightParams, intensity), lp.intensity);
    b.put_f32(offset_of!(LightParams, range), lp.range);
    b.put_u8(offset_of!(LightParams, shadows_enabled), lp.shadows_enabled);
    b.put_u8(offset_of!(LightParams, kind), lp.kind);
    b.into_bytes()
}

/// Builds zero-padded default bytes matching `CameraParams::default()`.
fn camera_params_default_bytes() -> Vec<u8> {
    let cp = CameraParams::default();
    let mut b = DefaultBuf::zeroed::<CameraParams>();
    b.put_f32s(offset_of!(CameraParams, clear_color), &cp.clear_color);
    b.put_f32(offset_of!(CameraParams, fov_deg), cp.fov_deg);
    b.put_f32(offset_of!(CameraParams, near), cp.near);
    b.put_f32(offset_of!(CameraParams, far), cp.far);
    b.put_u8(offset_of!(CameraParams, active), cp.active);
    b.into_bytes()
}

/// Builds zero-padded default bytes matching the live `TransformLayoutRes` in `world`.
fn transform_layout_default_bytes(world: &World) -> Vec<u8> {
    let tl = world
        .get_resource::<TransformLayoutRes>()
        .copied()
        .unwrap_or_default()
        .0;
    let mut b = DefaultBuf::zeroed::<TransformLayout>();
    b.put_u32(offset_of!(TransformLayout, size), tl.size);
    b.put_u32(offset_of!(TransformLayout, align), tl.align);
    b.put_u32(
        offset_of!(TransformLayout, translation_offset),
        tl.translation_offset,
    );
    b.put_u32(
        offset_of!(TransformLayout, rotation_offset),
        tl.rotation_offset,
    );
    b.put_u32(offset_of!(TransformLayout, scale_offset), tl.scale_offset);
    b.put_u32(offset_of!(TransformLayout, _pad), tl._pad);
    b.into_bytes()
}

macro_rules! host_type {
    (
        $ty:ty, $name:literal, readonly: $ro:expr, default: $def:expr,
        fields: [ $(($fname:literal, $mty:expr, $offset:expr, $fsize:expr, $falign:expr)),* $(,)? ]
    ) => {
        HostTypeSchema {
            name: $name.to_owned(),
            schema_hash: 0,
            size: size_of::<$ty>() as u32,
            align: align_of::<$ty>() as u32,
            readonly: $ro,
            fields: vec![
                $(
                    HostFieldSchema {
                        name: $fname.to_owned(),
                        ty: $mty,
                        offset: $offset as u32,
                        size: $fsize,
                        align: $falign,
                        readonly: $ro,
                    },
                )*
            ],
            default_bytes: $def,
        }
    };
}

/// Builds the canonical [`kratu::HostSchema`] matching `kalpa_sync` and built-in registry handles.
pub fn build_host_schema(world: &World) -> HostSchema {
    HostSchema {
        components: vec![
            host_type!(Transform, "Transform", readonly: false, default: transform_default_bytes(), fields: [
                ("translation", MirType::Vec3, offset_of!(Transform, translation), 12, 4),
                ("rotation", MirType::Quat, offset_of!(Transform, rotation), 16, 16),
                ("scale", MirType::Vec3, offset_of!(Transform, scale), 12, 4),
            ]),
            host_type!(GlobalTransform, "GlobalTransform", readonly: true, default: vec![0u8; size_of::<GlobalTransform>()], fields: []),
            host_type!(SurfaceParams, "SurfaceParams", readonly: false, default: surface_params_default_bytes(), fields: [
                ("base_color", MirType::Vec4, offset_of!(SurfaceParams, base_color), 16, 4),
                ("emissive", MirType::Vec4, offset_of!(SurfaceParams, emissive), 16, 4),
                ("metallic", MirType::F32, offset_of!(SurfaceParams, metallic), 4, 4),
                ("roughness", MirType::F32, offset_of!(SurfaceParams, roughness), 4, 4),
                ("unlit", MirType::U8, offset_of!(SurfaceParams, unlit), 1, 1),
                ("alpha_mode", MirType::U8, offset_of!(SurfaceParams, alpha_mode), 1, 1),
                ("cull_mode", MirType::U8, offset_of!(SurfaceParams, cull_mode), 1, 1),
                ("shader_defs", MirType::U32, offset_of!(SurfaceParams, shader_defs), 4, 4),
            ]),
            host_type!(ShaderUniforms, "ShaderUniforms", readonly: false, default: vec![0u8; size_of::<ShaderUniforms>()], fields: [
                ("params", MirType::Array(Box::new(MirType::Vec4), 8), offset_of!(ShaderUniforms, params), 128, 4),
            ]),
            host_type!(SurfaceAssets, "SurfaceAssets", readonly: false, default: vec![0u8; size_of::<SurfaceAssets>()], fields: [
                ("vert_shader", MirType::InlineStr(128), offset_of!(SurfaceAssets, vert_shader), 132, 4),
                ("frag_shader", MirType::InlineStr(128), offset_of!(SurfaceAssets, frag_shader), 132, 4),
                ("tex_paths", MirType::Array(Box::new(MirType::InlineStr(128)), 4), offset_of!(SurfaceAssets, tex_paths), 528, 4),
            ]),
            host_type!(MeshSource, "MeshSource", readonly: false, default: vec![0u8; size_of::<MeshSource>()], fields: [
                ("kind", MirType::U8, offset_of!(MeshSource, kind), 1, 1),
                ("dims", MirType::Vec4, offset_of!(MeshSource, dims), 16, 4),
                ("path", MirType::InlineStr(128), offset_of!(MeshSource, path), 132, 4),
            ]),
            host_type!(LightParams, "LightParams", readonly: false, default: light_params_default_bytes(), fields: [
                ("color", MirType::Vec4, offset_of!(LightParams, color), 16, 4),
                ("intensity", MirType::F32, offset_of!(LightParams, intensity), 4, 4),
                ("range", MirType::F32, offset_of!(LightParams, range), 4, 4),
                ("shadows_enabled", MirType::U8, offset_of!(LightParams, shadows_enabled), 1, 1),
                ("kind", MirType::U8, offset_of!(LightParams, kind), 1, 1),
            ]),
            host_type!(CameraParams, "CameraParams", readonly: false, default: camera_params_default_bytes(), fields: [
                ("clear_color", MirType::Vec4, offset_of!(CameraParams, clear_color), 16, 4),
                ("fov_deg", MirType::F32, offset_of!(CameraParams, fov_deg), 4, 4),
                ("near", MirType::F32, offset_of!(CameraParams, near), 4, 4),
                ("far", MirType::F32, offset_of!(CameraParams, far), 4, 4),
                ("active", MirType::U8, offset_of!(CameraParams, active), 1, 1),
            ]),
            host_type!(EntityName, "EntityName", readonly: false, default: vec![0u8; size_of::<EntityName>()], fields: [
                ("value", MirType::InlineStr(64), 0, 68, 4),
            ]),
            host_type!(KalpaDespawnOnExit, "DespawnOnExit", readonly: false, default: vec![0u8; size_of::<KalpaDespawnOnExit>()], fields: [
                ("state", MirType::U32, offset_of!(KalpaDespawnOnExit, state), 4, 4),
                ("variant", MirType::U32, offset_of!(KalpaDespawnOnExit, variant), 4, 4),
            ]),
            host_type!(ChildOf, "ChildOf", readonly: true, default: vec![0u8; size_of::<ChildOf>()], fields: [
                ("parent", MirType::Entity, 0, 8, 8),
            ]),
        ],
        resources: vec![
            host_type!(FrameTime, "FrameTime", readonly: true, default: vec![0u8; size_of::<FrameTime>()], fields: [
                ("dt", MirType::F32, offset_of!(FrameTime, dt), 4, 4),
                ("fixed_dt", MirType::F32, offset_of!(FrameTime, fixed_dt), 4, 4),
                ("elapsed", MirType::F64, offset_of!(FrameTime, elapsed), 8, 8),
                ("frame", MirType::U64, offset_of!(FrameTime, frame), 8, 8),
            ]),
            host_type!(InputSnapshot, "InputSnapshot", readonly: true, default: vec![0u8; size_of::<InputSnapshot>()], fields: [
                ("keys_down", MirType::Array(Box::new(MirType::U64), 4), offset_of!(InputSnapshot, keys_down), 32, 8),
                ("keys_just_pressed", MirType::Array(Box::new(MirType::U64), 4), offset_of!(InputSnapshot, keys_just_pressed), 32, 8),
                ("mouse_buttons", MirType::U32, offset_of!(InputSnapshot, mouse_buttons), 4, 4),
                ("cursor_pos", MirType::Vec2, offset_of!(InputSnapshot, cursor_pos), 8, 4),
                ("cursor_delta", MirType::Vec2, offset_of!(InputSnapshot, cursor_delta), 8, 4),
                ("scroll_delta", MirType::Vec2, offset_of!(InputSnapshot, scroll_delta), 8, 4),
            ]),
            host_type!(TransformLayout, "TransformLayout", readonly: true, default: transform_layout_default_bytes(world), fields: [
                ("size", MirType::U32, offset_of!(TransformLayout, size), 4, 4),
                ("align", MirType::U32, offset_of!(TransformLayout, align), 4, 4),
                ("translation_offset", MirType::U32, offset_of!(TransformLayout, translation_offset), 4, 4),
                ("rotation_offset", MirType::U32, offset_of!(TransformLayout, rotation_offset), 4, 4),
                ("scale_offset", MirType::U32, offset_of!(TransformLayout, scale_offset), 4, 4),
                ("pad", MirType::U32, offset_of!(TransformLayout, _pad), 4, 4),
            ]),
        ],
        events: Vec::new(),
        messages: vec![
            host_type!(u8, "AppExit", readonly: false, default: vec![0u8], fields: [
                ("code", MirType::U8, 0, 1, 1),
            ]),
        ],
        extern_fns: vec![HostFnSig {
            path: "math::quat_from_euler".to_owned(),
            symbol: HOST_QUAT_FROM_EULER_SYM.to_owned(),
            params: vec![MirType::Vec3],
            ret: MirType::Quat,
        }],
        extern_systems: Vec::new(),
        extern_sets: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// JIT Module Loading & Compilation Entry Points
// ---------------------------------------------------------------------------

/// Releases an uncommitted [`kratu::CompiledKratuModule`] whose ownership never entered the runtime.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn discard_compiled_kratu(module: kratu::CompiledKratuModule) {
    // SAFETY: `module` was never committed to `KalpaRuntimeState`, so no systems, observers,
    // exports, or `OnceQueues` hold function pointers into its JIT pages.
    unsafe { module.jit_module.free_memory() };
}

/// Loads a finalized [`kratu::CompiledKratuModule`] into `world` at a lifecycle-safe point.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_compiled_kratu_impl(
    world: &mut World,
    module: kratu::CompiledKratuModule,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    let trust_mode = crate::trust::current_trust_mode(world);
    if !matches!(trust_mode, crate::types::TrustMode::Normal)
        && !world.contains_resource::<crate::trust::VerifiedLoadToken>()
    {
        discard_compiled_kratu(module);
        return Err(ModLoadError::InvalidSignature);
    }

    if !is_lifecycle_safe_now(world) {
        discard_compiled_kratu(module);
        return Err(ModLoadError::ScheduleLeased);
    }

    let code_ptr = module.jit_module.get_finalized_function(module.init_func);
    if code_ptr.is_null() {
        discard_compiled_kratu(module);
        return Err(ModLoadError::InitFailed(KalpaResult::ERR_NOT_FOUND));
    }
    // SAFETY: `module.init_func` was compiled by `kratu::compile_jit` with signature
    // `ModuleInitFn` and finalized via `JITModule::finalize_definitions()`.
    let init_fn: ModuleInitFn =
        unsafe { core::mem::transmute::<*const u8, ModuleInitFn>(code_ptr) };

    run_module_init_and_commit(
        world,
        init_fn,
        heap_limit_bytes,
        ModuleBackend::Jit(Box::new(parking_lot::Mutex::new(module.jit_module))),
    )
}

/// Logs Kratu parser/sema diagnostics against `(file_name, source)` via `tracing::error!`.
fn log_diagnostics(file_name: &str, source: &str, diagnostics: &[kratu::Diagnostic]) {
    for diag in diagnostics {
        tracing::error!(
            target: "kalpa::kratu",
            file = file_name,
            "{}",
            diag.render(file_name, source)
        );
    }
}

/// Parses, analyzes, JIT-compiles, and loads a `.kratu` source string against [`build_host_schema`].
pub(crate) fn reload_kratu_source_impl(
    world: &mut World,
    source: &str,
    file_name: &str,
    heap_limit_bytes: usize,
) -> Result<ModId, KratuLoadError> {
    let trust_mode = crate::trust::current_trust_mode(world);
    let detached_sig = world
        .get_resource::<crate::trust::DetachedSigMap>()
        .and_then(|map| map.get(file_name));
    let verified_source = crate::trust::verify_kratu_source(
        &trust_mode,
        source,
        detached_sig.as_deref(),
        Some(Path::new(file_name)),
    )?;

    let parsed = kratu::parse(verified_source);
    if parsed
        .diagnostics
        .iter()
        .any(|d| d.severity == kratu::Severity::Error)
    {
        log_diagnostics(file_name, verified_source, &parsed.diagnostics);
        return Err(KratuLoadError::Diagnostics(parsed.diagnostics));
    }

    let schema = build_host_schema(world);
    let mir = match kratu::analyze(&parsed, &schema) {
        Ok(m) => m,
        Err(diags) => {
            log_diagnostics(file_name, verified_source, &diags);
            return Err(KratuLoadError::Diagnostics(diags));
        }
    };

    let (state_labels, enum_labels) = extract_mir_ui_labels(&mir);
    #[cfg(not(target_arch = "wasm32"))]
    let mod_id = {
        let compiled = kratu::compile_jit(&mir, &host_api_syms())?;
        crate::trust::with_verified_load_token(world, |w| {
            load_compiled_kratu_impl(w, compiled, heap_limit_bytes)
        })
        .map_err(KratuLoadError::Load)?
    };
    #[cfg(target_arch = "wasm32")]
    let mod_id = {
        let compiled = kratu::compile_wasm(&mir)?;
        crate::trust::with_verified_load_token(world, |w| {
            super::wasm_loader::load_compiled_kratu_wasm_impl(w, compiled, heap_limit_bytes)
        })
        .map_err(KratuLoadError::Load)?
    };
    apply_mir_ui_labels(world, &state_labels, &enum_labels);
    Ok(mod_id)
}

/// Extracted `(state_labels, enum_labels)` metadata from a [`kratu::MirModule`].
pub(crate) type MirUiLabels = (Vec<(String, Vec<String>)>, Vec<(u64, Vec<String>)>);

/// Extracts `(state_name, variant_names)` and `(enum_type_hash, variant_names)` from a [`kratu::MirModule`].
pub(crate) fn extract_mir_ui_labels(mir: &kratu::MirModule) -> MirUiLabels {
    let states = mir
        .states
        .iter()
        .map(|st| (st.name.clone(), st.variants.clone()))
        .collect();
    let enums = mir
        .enums
        .iter()
        .filter_map(|ty| match ty {
            MirType::Enum { variants, .. } => {
                let mut sorted = variants.clone();
                sorted.sort_by_key(|(_, disc)| *disc);
                let names = sorted.into_iter().map(|(n, _)| n).collect();
                Some((ty.type_hash(), names))
            }
            _ => None,
        })
        .collect();
    (states, enums)
}

/// Applies extracted state and enum variant labels to [`crate::DynamicStates`] and
/// [`super::registry::KalpaHostRegistry`], rebuilding the cached type metadata slice.
pub(crate) fn apply_mir_ui_labels(
    world: &mut World,
    states: &[(String, Vec<String>)],
    enums: &[(u64, Vec<String>)],
) {
    if states.is_empty() && enums.is_empty() {
        return;
    }
    let state_handles: Vec<(kalpa_abi::HandleId, String, Vec<String>)> = {
        let Some(mut reg) = world.get_resource_mut::<super::registry::KalpaHostRegistry>() else {
            return;
        };
        for &(type_hash, ref variants) in enums {
            reg.set_enum_variants(type_hash, variants.clone());
        }
        reg.rebuild_type_meta_cache();
        states
            .iter()
            .filter_map(|(name, variants)| {
                reg.lookup_by_name(super::registry::HandleKind::State, name)
                    .map(|h| (h, name.clone(), variants.clone()))
            })
            .collect()
    };
    if let Some(mut dyn_states) = world.get_resource_mut::<crate::states::DynamicStates>() {
        for (h, name, variants) in state_handles {
            dyn_states.set_state_metadata(h, name, variants);
        }
    }
    super::lifecycle_ffi::bump_registry_revision(world);
}
