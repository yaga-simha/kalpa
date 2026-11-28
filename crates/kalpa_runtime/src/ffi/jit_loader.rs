//! Quarantined Cranelift `JITModule` loader, host leaf symbols, and `HostSchema` builder.

use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::Arc;

use bevy::math::{EulerRot, Quat};
use bevy::prelude::{ChildOf, GlobalTransform, Transform, World};
use kalpa_abi::{KalpaResult, TransformLayout};
use kratu::jit::{HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM};
use kratu::mir::MirType;
use kratu::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema};

use super::ModuleInitFn;
use super::host_api::{HOST_API, HostCtxData, LoadCtxData, ModCtxData};
use super::lifecycle_ffi::{
    ModuleBackend, commit_staged_module, is_lifecycle_safe_now, map_init_error,
};
use super::mod_heap::ModHeap;
use super::registry::KalpaHostRegistry;
use crate::types::{
    EntityName, FrameTime, InputSnapshot, KalpaDespawnOnExit, KratuLoadError, ModId, ModLoadError,
    TransformLayoutRes,
};
use crate::{CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceParams};

const _: () = {
    assert!(size_of::<ChildOf>() == 8 && align_of::<ChildOf>() == 8);
    assert!(size_of::<TransformLayout>() == 24 && align_of::<TransformLayout>() == 4);
};

extern "C" fn host_sinf(x: f32) -> f32 {
    x.sin()
}

extern "C" fn host_cosf(x: f32) -> f32 {
    x.cos()
}

/// Direct-linked pure leaf converting XYZ Euler angles (radians) into an `[x, y, z, w]` quaternion.
///
/// # Safety
/// - `out_xyzw` MUST be non-null and writable for `[f32; 4]`.
unsafe extern "C" fn host_quat_from_euler(x: f32, y: f32, z: f32, out_xyzw: *mut [f32; 4]) {
    if out_xyzw.is_null() {
        return;
    }
    let arr = Quat::from_euler(EulerRot::XYZ, x, y, z).to_array();
    // SAFETY: Caller guarantees `out_xyzw` is non-null and writable for `[f32; 4]`.
    unsafe { ptr::write_unaligned(out_xyzw, arr) };
}

/// Returns the frozen 13 `HOST_API` slot symbols plus direct-linked pure host leaf symbols (zero `libc`).
pub fn host_api_syms() -> Vec<(&'static str, *const u8)> {
    let mut syms = vec![
        (HOST_SINF_SYM, host_sinf as *const u8),
        (HOST_COSF_SYM, host_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, host_quat_from_euler as *const u8),
    ];

    macro_rules! push_slot {
        ($name:expr, $opt:expr) => {
            if let Some(f) = $opt {
                syms.push(($name, f as *const u8));
            }
        };
    }

    push_slot!("kalpa_slot_register_module", HOST_API.register_module);
    push_slot!("kalpa_slot_resolve_handle", HOST_API.resolve_handle);
    push_slot!("kalpa_slot_for_each_chunk", HOST_API.for_each_chunk);
    push_slot!("kalpa_slot_iter_next_chunk", HOST_API.iter_next_chunk);
    push_slot!("kalpa_slot_res_ptr", HOST_API.res_ptr);
    push_slot!("kalpa_slot_entity_get", HOST_API.entity_get);
    push_slot!("kalpa_slot_cmd_flush_or_grow", HOST_API.cmd_flush_or_grow);
    push_slot!("kalpa_slot_mem_alloc", HOST_API.mem_alloc);
    push_slot!("kalpa_slot_mem_realloc", HOST_API.mem_realloc);
    push_slot!("kalpa_slot_mem_dealloc", HOST_API.mem_dealloc);
    push_slot!("kalpa_slot_spawn_task", HOST_API.spawn_task);
    push_slot!("kalpa_slot_call_exported", HOST_API.call_exported);
    push_slot!("kalpa_slot_log_or_fault", HOST_API.log_or_fault);

    syms
}

fn write_bytes_at(dst: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(end) = offset.checked_add(src.len())
        && end <= dst.len()
    {
        dst[offset..end].copy_from_slice(src);
    }
}

fn write_f32_slice_at(dst: &mut [u8], offset: usize, vals: &[f32]) {
    for (i, v) in vals.iter().enumerate() {
        write_bytes_at(dst, offset + i * 4, &v.to_ne_bytes());
    }
}

fn field(
    name: &str,
    ty: MirType,
    offset: usize,
    size: usize,
    align: usize,
    readonly: bool,
) -> HostFieldSchema {
    HostFieldSchema {
        name: name.to_owned(),
        ty,
        offset: offset as u32,
        size: size as u32,
        align: align as u32,
        readonly,
    }
}

/// Builds the canonical [`kratu::HostSchema`] matching `kalpa_sync` and `KalpaHostRegistry::init_builtins`.
pub fn build_host_schema(world: &World) -> HostSchema {
    let mut tf_default = vec![0u8; size_of::<Transform>()];
    write_f32_slice_at(
        &mut tf_default,
        offset_of!(Transform, translation),
        &Transform::IDENTITY.translation.to_array(),
    );
    write_f32_slice_at(
        &mut tf_default,
        offset_of!(Transform, rotation),
        &Transform::IDENTITY.rotation.to_array(),
    );
    write_f32_slice_at(
        &mut tf_default,
        offset_of!(Transform, scale),
        &Transform::IDENTITY.scale.to_array(),
    );

    let sp = SurfaceParams::default();
    let mut sp_default = vec![0u8; size_of::<SurfaceParams>()];
    write_f32_slice_at(
        &mut sp_default,
        offset_of!(SurfaceParams, base_color),
        &sp.base_color,
    );
    write_f32_slice_at(
        &mut sp_default,
        offset_of!(SurfaceParams, emissive),
        &sp.emissive,
    );
    write_bytes_at(
        &mut sp_default,
        offset_of!(SurfaceParams, metallic),
        &sp.metallic.to_ne_bytes(),
    );
    write_bytes_at(
        &mut sp_default,
        offset_of!(SurfaceParams, roughness),
        &sp.roughness.to_ne_bytes(),
    );
    sp_default[offset_of!(SurfaceParams, unlit)] = sp.unlit;
    sp_default[offset_of!(SurfaceParams, alpha_mode)] = sp.alpha_mode;
    sp_default[offset_of!(SurfaceParams, cull_mode)] = sp.cull_mode;
    write_bytes_at(
        &mut sp_default,
        offset_of!(SurfaceParams, shader_defs),
        &sp.shader_defs.to_ne_bytes(),
    );

    let lp = LightParams::default();
    let mut lp_default = vec![0u8; size_of::<LightParams>()];
    write_f32_slice_at(&mut lp_default, offset_of!(LightParams, color), &lp.color);
    write_bytes_at(
        &mut lp_default,
        offset_of!(LightParams, intensity),
        &lp.intensity.to_ne_bytes(),
    );
    write_bytes_at(
        &mut lp_default,
        offset_of!(LightParams, range),
        &lp.range.to_ne_bytes(),
    );
    lp_default[offset_of!(LightParams, shadows_enabled)] = lp.shadows_enabled;
    lp_default[offset_of!(LightParams, kind)] = lp.kind;

    let cp = CameraParams::default();
    let mut cp_default = vec![0u8; size_of::<CameraParams>()];
    write_f32_slice_at(
        &mut cp_default,
        offset_of!(CameraParams, clear_color),
        &cp.clear_color,
    );
    write_bytes_at(
        &mut cp_default,
        offset_of!(CameraParams, fov_deg),
        &cp.fov_deg.to_ne_bytes(),
    );
    write_bytes_at(
        &mut cp_default,
        offset_of!(CameraParams, near),
        &cp.near.to_ne_bytes(),
    );
    write_bytes_at(
        &mut cp_default,
        offset_of!(CameraParams, far),
        &cp.far.to_ne_bytes(),
    );
    cp_default[offset_of!(CameraParams, active)] = cp.active;

    let tl = world
        .get_resource::<TransformLayoutRes>()
        .copied()
        .unwrap_or_default()
        .0;
    let mut tl_default = vec![0u8; size_of::<TransformLayout>()];
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, size),
        &tl.size.to_ne_bytes(),
    );
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, align),
        &tl.align.to_ne_bytes(),
    );
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, translation_offset),
        &tl.translation_offset.to_ne_bytes(),
    );
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, rotation_offset),
        &tl.rotation_offset.to_ne_bytes(),
    );
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, scale_offset),
        &tl.scale_offset.to_ne_bytes(),
    );
    write_bytes_at(
        &mut tl_default,
        offset_of!(TransformLayout, _pad),
        &tl._pad.to_ne_bytes(),
    );

    HostSchema {
        components: vec![
            HostTypeSchema {
                name: "Transform".to_owned(),
                schema_hash: 0,
                size: size_of::<Transform>() as u32,
                align: align_of::<Transform>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "translation",
                        MirType::Vec3,
                        offset_of!(Transform, translation),
                        12,
                        4,
                        false,
                    ),
                    field(
                        "rotation",
                        MirType::Quat,
                        offset_of!(Transform, rotation),
                        16,
                        16,
                        false,
                    ),
                    field(
                        "scale",
                        MirType::Vec3,
                        offset_of!(Transform, scale),
                        12,
                        4,
                        false,
                    ),
                ],
                default_bytes: tf_default,
            },
            HostTypeSchema {
                name: "GlobalTransform".to_owned(),
                schema_hash: 0,
                size: size_of::<GlobalTransform>() as u32,
                align: align_of::<GlobalTransform>() as u32,
                readonly: true,
                fields: Vec::new(),
                default_bytes: vec![0u8; size_of::<GlobalTransform>()],
            },
            HostTypeSchema {
                name: "SurfaceParams".to_owned(),
                schema_hash: 0,
                size: size_of::<SurfaceParams>() as u32,
                align: align_of::<SurfaceParams>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "base_color",
                        MirType::Vec4,
                        offset_of!(SurfaceParams, base_color),
                        16,
                        4,
                        false,
                    ),
                    field(
                        "emissive",
                        MirType::Vec4,
                        offset_of!(SurfaceParams, emissive),
                        16,
                        4,
                        false,
                    ),
                    field(
                        "metallic",
                        MirType::F32,
                        offset_of!(SurfaceParams, metallic),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "roughness",
                        MirType::F32,
                        offset_of!(SurfaceParams, roughness),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "unlit",
                        MirType::U8,
                        offset_of!(SurfaceParams, unlit),
                        1,
                        1,
                        false,
                    ),
                    field(
                        "alpha_mode",
                        MirType::U8,
                        offset_of!(SurfaceParams, alpha_mode),
                        1,
                        1,
                        false,
                    ),
                    field(
                        "cull_mode",
                        MirType::U8,
                        offset_of!(SurfaceParams, cull_mode),
                        1,
                        1,
                        false,
                    ),
                    field(
                        "shader_defs",
                        MirType::U32,
                        offset_of!(SurfaceParams, shader_defs),
                        4,
                        4,
                        false,
                    ),
                ],
                default_bytes: sp_default,
            },
            HostTypeSchema {
                name: "ShaderUniforms".to_owned(),
                schema_hash: 0,
                size: size_of::<ShaderUniforms>() as u32,
                align: align_of::<ShaderUniforms>() as u32,
                readonly: false,
                fields: vec![field(
                    "params",
                    MirType::Array(Box::new(MirType::Vec4), 8),
                    offset_of!(ShaderUniforms, params),
                    128,
                    4,
                    false,
                )],
                default_bytes: vec![0u8; size_of::<ShaderUniforms>()],
            },
            HostTypeSchema {
                name: "SurfaceAssets".to_owned(),
                schema_hash: 0,
                size: size_of::<SurfaceAssets>() as u32,
                align: align_of::<SurfaceAssets>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "vert_shader",
                        MirType::InlineStr(128),
                        offset_of!(SurfaceAssets, vert_shader),
                        132,
                        4,
                        false,
                    ),
                    field(
                        "frag_shader",
                        MirType::InlineStr(128),
                        offset_of!(SurfaceAssets, frag_shader),
                        132,
                        4,
                        false,
                    ),
                    field(
                        "tex_paths",
                        MirType::Array(Box::new(MirType::InlineStr(128)), 4),
                        offset_of!(SurfaceAssets, tex_paths),
                        528,
                        4,
                        false,
                    ),
                ],
                default_bytes: vec![0u8; size_of::<SurfaceAssets>()],
            },
            HostTypeSchema {
                name: "MeshSource".to_owned(),
                schema_hash: 0,
                size: size_of::<MeshSource>() as u32,
                align: align_of::<MeshSource>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "kind",
                        MirType::U8,
                        offset_of!(MeshSource, kind),
                        1,
                        1,
                        false,
                    ),
                    field(
                        "dims",
                        MirType::Vec4,
                        offset_of!(MeshSource, dims),
                        16,
                        4,
                        false,
                    ),
                    field(
                        "path",
                        MirType::InlineStr(128),
                        offset_of!(MeshSource, path),
                        132,
                        4,
                        false,
                    ),
                ],
                default_bytes: vec![0u8; size_of::<MeshSource>()],
            },
            HostTypeSchema {
                name: "LightParams".to_owned(),
                schema_hash: 0,
                size: size_of::<LightParams>() as u32,
                align: align_of::<LightParams>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "color",
                        MirType::Vec4,
                        offset_of!(LightParams, color),
                        16,
                        4,
                        false,
                    ),
                    field(
                        "intensity",
                        MirType::F32,
                        offset_of!(LightParams, intensity),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "range",
                        MirType::F32,
                        offset_of!(LightParams, range),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "shadows_enabled",
                        MirType::U8,
                        offset_of!(LightParams, shadows_enabled),
                        1,
                        1,
                        false,
                    ),
                    field(
                        "kind",
                        MirType::U8,
                        offset_of!(LightParams, kind),
                        1,
                        1,
                        false,
                    ),
                ],
                default_bytes: lp_default,
            },
            HostTypeSchema {
                name: "CameraParams".to_owned(),
                schema_hash: 0,
                size: size_of::<CameraParams>() as u32,
                align: align_of::<CameraParams>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "clear_color",
                        MirType::Vec4,
                        offset_of!(CameraParams, clear_color),
                        16,
                        4,
                        false,
                    ),
                    field(
                        "fov_deg",
                        MirType::F32,
                        offset_of!(CameraParams, fov_deg),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "near",
                        MirType::F32,
                        offset_of!(CameraParams, near),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "far",
                        MirType::F32,
                        offset_of!(CameraParams, far),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "active",
                        MirType::U8,
                        offset_of!(CameraParams, active),
                        1,
                        1,
                        false,
                    ),
                ],
                default_bytes: cp_default,
            },
            HostTypeSchema {
                name: "EntityName".to_owned(),
                schema_hash: 0,
                size: size_of::<EntityName>() as u32,
                align: align_of::<EntityName>() as u32,
                readonly: false,
                fields: vec![field("value", MirType::InlineStr(64), 0, 68, 4, false)],
                default_bytes: vec![0u8; size_of::<EntityName>()],
            },
            HostTypeSchema {
                name: "DespawnOnExit".to_owned(),
                schema_hash: 0,
                size: size_of::<KalpaDespawnOnExit>() as u32,
                align: align_of::<KalpaDespawnOnExit>() as u32,
                readonly: false,
                fields: vec![
                    field(
                        "state",
                        MirType::U32,
                        offset_of!(KalpaDespawnOnExit, state),
                        4,
                        4,
                        false,
                    ),
                    field(
                        "variant",
                        MirType::U32,
                        offset_of!(KalpaDespawnOnExit, variant),
                        4,
                        4,
                        false,
                    ),
                ],
                default_bytes: vec![0u8; size_of::<KalpaDespawnOnExit>()],
            },
            HostTypeSchema {
                name: "ChildOf".to_owned(),
                schema_hash: 0,
                size: size_of::<ChildOf>() as u32,
                align: align_of::<ChildOf>() as u32,
                readonly: true,
                fields: vec![field("parent", MirType::Entity, 0, 8, 8, true)],
                default_bytes: vec![0u8; size_of::<ChildOf>()],
            },
        ],
        resources: vec![
            HostTypeSchema {
                name: "FrameTime".to_owned(),
                schema_hash: 0,
                size: size_of::<FrameTime>() as u32,
                align: align_of::<FrameTime>() as u32,
                readonly: true,
                fields: vec![
                    field("dt", MirType::F32, offset_of!(FrameTime, dt), 4, 4, true),
                    field(
                        "fixed_dt",
                        MirType::F32,
                        offset_of!(FrameTime, fixed_dt),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "elapsed",
                        MirType::F64,
                        offset_of!(FrameTime, elapsed),
                        8,
                        8,
                        true,
                    ),
                    field(
                        "frame",
                        MirType::U64,
                        offset_of!(FrameTime, frame),
                        8,
                        8,
                        true,
                    ),
                ],
                default_bytes: vec![0u8; size_of::<FrameTime>()],
            },
            HostTypeSchema {
                name: "InputSnapshot".to_owned(),
                schema_hash: 0,
                size: size_of::<InputSnapshot>() as u32,
                align: align_of::<InputSnapshot>() as u32,
                readonly: true,
                fields: vec![
                    field(
                        "keys_down",
                        MirType::Array(Box::new(MirType::U64), 4),
                        offset_of!(InputSnapshot, keys_down),
                        32,
                        8,
                        true,
                    ),
                    field(
                        "keys_just_pressed",
                        MirType::Array(Box::new(MirType::U64), 4),
                        offset_of!(InputSnapshot, keys_just_pressed),
                        32,
                        8,
                        true,
                    ),
                    field(
                        "mouse_buttons",
                        MirType::U32,
                        offset_of!(InputSnapshot, mouse_buttons),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "cursor_pos",
                        MirType::Vec2,
                        offset_of!(InputSnapshot, cursor_pos),
                        8,
                        4,
                        true,
                    ),
                    field(
                        "cursor_delta",
                        MirType::Vec2,
                        offset_of!(InputSnapshot, cursor_delta),
                        8,
                        4,
                        true,
                    ),
                    field(
                        "scroll_delta",
                        MirType::Vec2,
                        offset_of!(InputSnapshot, scroll_delta),
                        8,
                        4,
                        true,
                    ),
                ],
                default_bytes: vec![0u8; size_of::<InputSnapshot>()],
            },
            HostTypeSchema {
                name: "TransformLayout".to_owned(),
                schema_hash: 0,
                size: size_of::<TransformLayout>() as u32,
                align: align_of::<TransformLayout>() as u32,
                readonly: true,
                fields: vec![
                    field(
                        "size",
                        MirType::U32,
                        offset_of!(TransformLayout, size),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "align",
                        MirType::U32,
                        offset_of!(TransformLayout, align),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "translation_offset",
                        MirType::U32,
                        offset_of!(TransformLayout, translation_offset),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "rotation_offset",
                        MirType::U32,
                        offset_of!(TransformLayout, rotation_offset),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "scale_offset",
                        MirType::U32,
                        offset_of!(TransformLayout, scale_offset),
                        4,
                        4,
                        true,
                    ),
                    field(
                        "pad",
                        MirType::U32,
                        offset_of!(TransformLayout, _pad),
                        4,
                        4,
                        true,
                    ),
                ],
                default_bytes: tl_default,
            },
        ],
        events: Vec::new(),
        messages: vec![HostTypeSchema {
            name: "AppExit".to_owned(),
            schema_hash: 0,
            size: 1,
            align: 1,
            readonly: false,
            fields: vec![field("code", MirType::U8, 0, 1, 1, false)],
            default_bytes: vec![0u8],
        }],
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

/// Releases an uncommitted [`kratu::CompiledKratuModule`] whose ownership never entered [`KalpaRuntimeState`].
pub(crate) fn discard_compiled_kratu(module: kratu::CompiledKratuModule) {
    // SAFETY: `module` was never committed to `KalpaRuntimeState`, so no systems/observers reference its pages.
    unsafe { module.jit_module.free_memory() };
}

/// Loads a finalized [`kratu::CompiledKratuModule`] into `world` at a lifecycle-safe point.
pub(crate) fn load_compiled_kratu_impl(
    world: &mut World,
    module: kratu::CompiledKratuModule,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    if !is_lifecycle_safe_now(world) {
        // SAFETY: `module` was not registered in `KalpaRuntimeState`; freeing uncommitted pages now.
        unsafe { module.jit_module.free_memory() };
        return Err(ModLoadError::ScheduleLeased);
    }

    let code_ptr = module.jit_module.get_finalized_function(module.init_func);
    if code_ptr.is_null() {
        // SAFETY: `module` failed symbol lookup before registration; freeing uncommitted pages now.
        unsafe { module.jit_module.free_memory() };
        return Err(ModLoadError::InitFailed(KalpaResult::ERR_NOT_FOUND));
    }
    // SAFETY: `module.init_func` was compiled by `kratu::compile_jit` with signature `ModuleInitFn`
    // and finalized via `JITModule::finalize_definitions()`.
    let init_fn: ModuleInitFn = unsafe { core::mem::transmute(code_ptr) };

    let faulted = Arc::new(AtomicBool::new(false));
    let mut mod_ctx = Box::new(ModCtxData {
        heap: ModHeap::new(heap_limit_bytes),
    });

    let reg_ptr = world
        .get_resource::<KalpaHostRegistry>()
        .map_or(core::ptr::null_mut(), |r| {
            (r as *const KalpaHostRegistry) as *mut KalpaHostRegistry
        });

    let host_ctx = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted),
        registry_during_init: AtomicPtr::new(reg_ptr),
    });

    let (init_res, staged, last_err) = {
        let mut load_ctx = LoadCtxData {
            world,
            staged: None,
            last_error: None,
        };
        let load_ctx_ptr = (&mut load_ctx as *mut LoadCtxData<'_>).cast::<kalpa_abi::LoadCtx>();
        let host_ctx_ptr = (&*host_ctx as *const HostCtxData).cast::<kalpa_abi::HostCtx>();
        let mod_ctx_ptr = (&mut *mod_ctx as *mut ModCtxData).cast::<kalpa_abi::ModCtx>();
        // SAFETY: All 4 pointers match the frozen `ModuleInitFn` contract for the duration of `init_fn`.
        let res = unsafe { init_fn(&HOST_API, load_ctx_ptr, host_ctx_ptr, mod_ctx_ptr) };
        (res, load_ctx.staged, load_ctx.last_error)
    };
    host_ctx
        .registry_during_init
        .store(core::ptr::null_mut(), Ordering::Release);

    if init_res != KalpaResult::OK || staged.is_none() {
        drop(mod_ctx);
        drop(host_ctx);
        // SAFETY: Initialization failed or yielded no staged module; nothing references `jit_module`.
        unsafe { module.jit_module.free_memory() };
        return Err(map_init_error(init_res, last_err));
    }

    let Some(staged) = staged else {
        drop(mod_ctx);
        drop(host_ctx);
        // SAFETY: Same as above (`staged` is `None`).
        unsafe { module.jit_module.free_memory() };
        return Err(ModLoadError::InitFailed(KalpaResult::ERR_INVALID_ARG));
    };

    commit_staged_module(
        world,
        staged,
        faulted,
        mod_ctx,
        host_ctx,
        ModuleBackend::Jit(Box::new(parking_lot::Mutex::new(module.jit_module))),
    )
}

/// Parses, analyzes, JIT-compiles, and loads a `.kratu` source string against [`build_host_schema`].
pub(crate) fn reload_kratu_source_impl(
    world: &mut World,
    source: &str,
    file_name: &str,
    heap_limit_bytes: usize,
) -> Result<ModId, KratuLoadError> {
    let parsed = kratu::parse(source);
    if parsed
        .diagnostics
        .iter()
        .any(|d| d.severity == kratu::Severity::Error)
    {
        for diag in &parsed.diagnostics {
            tracing::error!(
                target: "kalpa::kratu",
                file = file_name,
                "{}",
                diag.render(file_name, source)
            );
        }
        return Err(KratuLoadError::Diagnostics(parsed.diagnostics));
    }

    let schema = build_host_schema(world);
    let mir = match kratu::analyze(&parsed, &schema) {
        Ok(m) => m,
        Err(diags) => {
            for diag in &diags {
                tracing::error!(
                    target: "kalpa::kratu",
                    file = file_name,
                    "{}",
                    diag.render(file_name, source)
                );
            }
            return Err(KratuLoadError::Diagnostics(diags));
        }
    };

    let compiled = kratu::compile_jit(&mir, &host_api_syms())?;
    load_compiled_kratu_impl(world, compiled, heap_limit_bytes).map_err(KratuLoadError::Load)
}
