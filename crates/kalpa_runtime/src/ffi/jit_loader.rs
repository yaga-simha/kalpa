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
use bevy::curve::{Curve, easing::EaseFunction};
#[cfg(not(target_arch = "wasm32"))]
use bevy::math::{EulerRot, Quat};
use bevy::prelude::{ChildOf, GlobalTransform, Transform, World};
#[cfg(not(target_arch = "wasm32"))]
use kalpa_abi::KalpaResult;
use kalpa_abi::TransformLayout;
use kratu::backend_types::HOST_QUAT_FROM_EULER_SYM;
#[cfg(not(target_arch = "wasm32"))]
use kratu::backend_types::{HOST_COSF_SYM, HOST_SINF_SYM};
use kratu::mir::{ExternParamMode, HostItemKind, MirType};
use kratu::{DisabledFeatureSymbol, HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema};

#[cfg(not(target_arch = "wasm32"))]
use super::ModuleInitFn;
#[cfg(not(target_arch = "wasm32"))]
use super::host_api::HOST_API;
#[cfg(not(target_arch = "wasm32"))]
use super::lifecycle_ffi::{ModuleBackend, is_lifecycle_safe_now, run_module_init_and_commit};
use super::registry::{
    HandleKind, KalpaHostRegistry, ManifestHostItemKind, clean_default_bytes,
    runtime_disabled_sync_catalog,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::types::ModLoadError;
use crate::types::{
    EntityName, ExternalSetRegistry, FrameTime, InputSnapshot, KalpaDespawnOnExit, KratuLoadError,
    ModId, TransformLayoutRes,
};
use kalpa_sync::schema::{SyncFieldType, SyncItemKind, sync_leaf_fns, sync_type_schemas};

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

/// Direct-linked pure leaf computing `FrameTime::wrapped_secs(period)` in `f64` precision.
#[cfg(not(target_arch = "wasm32"))]
extern "C" fn host_frame_time_wrapped_secs(elapsed: f64, period: f32) -> f32 {
    if period <= 0.0 || !period.is_finite() {
        return 0.0;
    }
    elapsed.rem_euclid(period as f64) as f32
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! def_ease_leaf {
    ($fn_name:ident, $variant:expr) => {
        extern "C" fn $fn_name(t: f32) -> f32 {
            $variant.sample_clamped(t)
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_cubic_in_out, EaseFunction::CubicInOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_quad_in_out, EaseFunction::QuadraticInOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_smoothstep, EaseFunction::SmoothStep);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_elastic_out, EaseFunction::ElasticOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_bounce_out, EaseFunction::BounceOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_back_out, EaseFunction::BackOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_sine_in_out, EaseFunction::SineInOut);
#[cfg(not(target_arch = "wasm32"))]
def_ease_leaf!(host_ease_expo_out, EaseFunction::ExponentialOut);

/// Returns the frozen 13 `HOST_API` slot symbols plus direct-linked pure host leaf symbols (zero `libc`).
#[cfg(not(target_arch = "wasm32"))]
pub fn host_api_syms() -> Vec<(&'static str, *const u8)> {
    let mut syms = vec![
        (HOST_SINF_SYM, host_sinf as *const u8),
        (HOST_COSF_SYM, host_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, host_quat_from_euler as *const u8),
        (
            "host_frame_time_wrapped_secs",
            host_frame_time_wrapped_secs as *const u8,
        ),
        (
            "host_ease_cubic_in_out",
            host_ease_cubic_in_out as *const u8,
        ),
        ("host_ease_quad_in_out", host_ease_quad_in_out as *const u8),
        ("host_ease_smoothstep", host_ease_smoothstep as *const u8),
        ("host_ease_elastic_out", host_ease_elastic_out as *const u8),
        ("host_ease_bounce_out", host_ease_bounce_out as *const u8),
        ("host_ease_back_out", host_ease_back_out as *const u8),
        ("host_ease_sine_in_out", host_ease_sine_in_out as *const u8),
        ("host_ease_expo_out", host_ease_expo_out as *const u8),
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

    for leaf in sync_leaf_fns() {
        syms.push((leaf.symbol, (leaf.ptr)()));
    }

    syms
}

/// Returns [`host_api_syms`] combined with all custom leaf functions registered in `world`'s
/// [`KalpaHostRegistry`].
#[cfg(not(target_arch = "wasm32"))]
pub fn host_api_syms_for_world(world: &World) -> Vec<(&'static str, *const u8)> {
    let mut syms = host_api_syms();
    if let Some(reg) = world.get_resource::<KalpaHostRegistry>() {
        for leaf in reg.host_leaf_fns() {
            syms.push((leaf.symbol, leaf.ptr_addr as *const u8));
        }
    }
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
            ..HostTypeSchema::default()
        }
    };
}

fn mir_type_from_sync_field(ft: SyncFieldType, known_structs: &[HostTypeSchema]) -> MirType {
    match ft {
        SyncFieldType::Bool => MirType::Bool,
        SyncFieldType::U8 => MirType::U8,
        SyncFieldType::I8 => MirType::I8,
        SyncFieldType::U16 => MirType::U16,
        SyncFieldType::I16 => MirType::I16,
        SyncFieldType::U32 => MirType::U32,
        SyncFieldType::I32 => MirType::I32,
        SyncFieldType::U64 => MirType::U64,
        SyncFieldType::F32 => MirType::F32,
        SyncFieldType::F64 => MirType::F64,
        SyncFieldType::Vec2 => MirType::Vec2,
        SyncFieldType::Vec3 => MirType::Vec3,
        SyncFieldType::Vec4 => MirType::Vec4,
        SyncFieldType::Entity => MirType::Entity,
        SyncFieldType::InlineStr(cap) => MirType::InlineStr(cap as u32),
        SyncFieldType::U32Array(n) => MirType::Array(Box::new(MirType::U32), n as u32),
        SyncFieldType::Vec4Array(n) => MirType::Array(Box::new(MirType::Vec4), n as u32),
        SyncFieldType::InlineStrArray { str_cap, count } => {
            MirType::Array(Box::new(MirType::InlineStr(str_cap as u32)), count as u32)
        }
        SyncFieldType::Struct(name) => parse_mir_type(name, known_structs),
    }
}

fn parse_mir_type(raw: &str, known_structs: &[HostTypeSchema]) -> MirType {
    let s = raw.trim();
    match s {
        "" | "()" | "Unit" => MirType::Unit,
        "bool" | "Bool" => MirType::Bool,
        "u8" | "U8" => MirType::U8,
        "i8" | "I8" => MirType::I8,
        "u16" | "U16" => MirType::U16,
        "i16" | "I16" => MirType::I16,
        "u32" | "U32" => MirType::U32,
        "i32" | "I32" => MirType::I32,
        "u64" | "U64" => MirType::U64,
        "i64" | "I64" => MirType::I64,
        "usize" | "Usize" => MirType::Usize,
        "f32" | "F32" => MirType::F32,
        "f64" | "F64" => MirType::F64,
        "vec2" | "Vec2" => MirType::Vec2,
        "vec3" | "Vec3" => MirType::Vec3,
        "vec4" | "Vec4" => MirType::Vec4,
        "quat" | "Quat" => MirType::Quat,
        "mat4" | "Mat4" => MirType::Mat4,
        "Entity" | "entity" => MirType::Entity,
        _ => {
            if let Some(inner) = s
                .strip_prefix("InlineStr<")
                .and_then(|r| r.strip_suffix('>'))
                && let Ok(cap) = inner.trim().parse::<u32>()
            {
                return MirType::InlineStr(cap);
            }
            if let Some(inner) = s.strip_prefix("Option<").and_then(|r| r.strip_suffix('>')) {
                return MirType::Option(Box::new(parse_mir_type(inner, known_structs)));
            }
            if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']'))
                && let Some((elem, len_str)) = split_top_level_semicolon(inner)
                && let Ok(len) = len_str.trim().parse::<u32>()
            {
                return MirType::Array(Box::new(parse_mir_type(elem, known_structs)), len);
            }
            if let Some(st) = known_structs.iter().find(|c| c.name == s && c.size > 0) {
                return MirType::Struct {
                    name: st.name.clone(),
                    size: st.size,
                    align: st.align,
                    fields: st
                        .fields
                        .iter()
                        .map(|f| kratu::mir::MirField {
                            name: f.name.clone(),
                            ty: f.ty.clone(),
                            offset: f.offset,
                            size: f.size,
                            align: f.align,
                            type_hash: f.ty.type_hash(),
                            type_tag: f.ty.abi_field_tag().unwrap_or(0),
                            is_padding: false,
                        })
                        .collect(),
                };
            }
            MirType::OpaqueResource(s.to_owned())
        }
    }
}

fn split_top_level_semicolon(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    let mut split_idx = None;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '<' | '(' => depth += 1,
            ']' | '>' | ')' => depth = depth.saturating_sub(1),
            ';' if depth == 0 => split_idx = Some(idx),
            _ => {}
        }
    }
    split_idx.map(|idx| (&s[..idx], &s[idx + 1..]))
}

/// Builds the canonical [`kratu::HostSchema`] matching `kalpa_sync`, built-in registry handles,
/// and all dynamically registered components, opaque resources, events, messages, sets, and leaf fns.
pub fn build_host_schema(world: &World) -> HostSchema {
    let mut components = vec![
        host_type!(Transform, "Transform", readonly: false, default: transform_default_bytes(), fields: [
            ("translation", MirType::Vec3, offset_of!(Transform, translation), 12, 4),
            ("rotation", MirType::Quat, offset_of!(Transform, rotation), 16, 16),
            ("scale", MirType::Vec3, offset_of!(Transform, scale), 12, 4),
        ]),
        host_type!(GlobalTransform, "GlobalTransform", readonly: true, default: vec![0u8; size_of::<GlobalTransform>()], fields: []),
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
    ];

    let component_import_paths = [
        ("Transform", "bevy::prelude::Transform"),
        ("GlobalTransform", "bevy::prelude::GlobalTransform"),
        ("EntityName", "bevy::prelude::Name"),
        ("DespawnOnExit", "bevy::state::state_scoped::DespawnOnExit"),
        ("ChildOf", "bevy::prelude::ChildOf"),
    ];
    for c in &mut components {
        if let Some((_, path)) = component_import_paths.iter().find(|(n, _)| *n == c.name) {
            c.rust_import_path = (*path).to_owned();
        }
    }

    let mut resources = vec![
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
            ("gamepad_left_stick", MirType::Vec2, offset_of!(InputSnapshot, gamepad_left_stick), 8, 4),
            ("gamepad_right_stick", MirType::Vec2, offset_of!(InputSnapshot, gamepad_right_stick), 8, 4),
            ("gamepad_left_trigger", MirType::F32, offset_of!(InputSnapshot, gamepad_left_trigger), 4, 4),
            ("gamepad_right_trigger", MirType::F32, offset_of!(InputSnapshot, gamepad_right_trigger), 4, 4),
            ("gamepad_buttons", MirType::U32, offset_of!(InputSnapshot, gamepad_buttons), 4, 4),
            ("gamepad_just_pressed", MirType::U32, offset_of!(InputSnapshot, gamepad_just_pressed), 4, 4),
        ]),
        host_type!(TransformLayout, "TransformLayout", readonly: true, default: transform_layout_default_bytes(world), fields: [
            ("size", MirType::U32, offset_of!(TransformLayout, size), 4, 4),
            ("align", MirType::U32, offset_of!(TransformLayout, align), 4, 4),
            ("translation_offset", MirType::U32, offset_of!(TransformLayout, translation_offset), 4, 4),
            ("rotation_offset", MirType::U32, offset_of!(TransformLayout, rotation_offset), 4, 4),
            ("scale_offset", MirType::U32, offset_of!(TransformLayout, scale_offset), 4, 4),
            ("pad", MirType::U32, offset_of!(TransformLayout, _pad), 4, 4),
        ]),
    ];
    for r in &mut resources {
        r.kind = HostItemKind::Resource;
    }

    let mut events = Vec::new();
    let mut messages = vec![
        host_type!(u8, "AppExit", readonly: false, default: vec![0u8], fields: [
            ("code", MirType::U8, 0, 1, 1),
        ]),
    ];
    messages[0].kind = HostItemKind::Message;
    messages[0].rust_import_path = "bevy::app::AppExit".to_owned();

    let mut structs = Vec::new();
    for st in sync_type_schemas() {
        let kind = match st.kind {
            SyncItemKind::Component => HostItemKind::Component,
            SyncItemKind::Struct => HostItemKind::Struct,
            SyncItemKind::Resource => HostItemKind::Resource,
            SyncItemKind::OpaqueResource => HostItemKind::OpaqueResource,
            SyncItemKind::Message => HostItemKind::Message,
            SyncItemKind::EventPayload => HostItemKind::EntityEvent,
        };
        let ty_schema = HostTypeSchema {
            name: st.name.to_owned(),
            kind,
            schema_hash: 0,
            size: st.size,
            align: st.align,
            readonly: st.readonly,
            is_sparse: st.is_sparse,
            fields: st
                .fields
                .iter()
                .map(|f| HostFieldSchema {
                    name: f.name.to_owned(),
                    ty: mir_type_from_sync_field(f.ty, &structs),
                    offset: f.offset,
                    size: f.size,
                    align: f.align,
                    readonly: st.readonly,
                })
                .collect(),
            default_bytes: st.default_bytes,
            rust_import_path: st.rust_import_path.to_owned(),
            rust_plugin_path: Some(st.rust_plugin_path.to_owned()),
            required_feature: Some(format!("kalpa/{}", st.required_feature)),
        };
        match st.kind {
            SyncItemKind::Component => components.push(ty_schema),
            SyncItemKind::Struct => structs.push(ty_schema),
            SyncItemKind::Resource | SyncItemKind::OpaqueResource => resources.push(ty_schema),
            SyncItemKind::Message => messages.push(ty_schema),
            SyncItemKind::EventPayload => {
                if st.name == "PointerEventPayload" {
                    for ev_name in [
                        "pointer_press",
                        "pointer_release",
                        "pointer_click",
                        "pointer_over",
                        "pointer_out",
                    ] {
                        let mut alias = ty_schema.clone();
                        alias.name = ev_name.to_owned();
                        events.push(alias);
                    }
                }
                events.push(ty_schema);
            }
        }
    }

    let mut extern_fns = vec![HostFnSig {
        path: "math::quat_from_euler".to_owned(),
        symbol: HOST_QUAT_FROM_EULER_SYM.to_owned(),
        params: vec![MirType::Vec3],
        ret: MirType::Quat,
        ..HostFnSig::default()
    }];
    for (path, symbol) in [
        ("ease::cubic_in_out", "host_ease_cubic_in_out"),
        ("ease::quad_in_out", "host_ease_quad_in_out"),
        ("ease::smoothstep", "host_ease_smoothstep"),
        ("ease::elastic_out", "host_ease_elastic_out"),
        ("ease::bounce_out", "host_ease_bounce_out"),
        ("ease::back_out", "host_ease_back_out"),
        ("ease::sine_in_out", "host_ease_sine_in_out"),
        ("ease::expo_out", "host_ease_expo_out"),
    ] {
        extern_fns.push(HostFnSig {
            path: path.to_owned(),
            symbol: symbol.to_owned(),
            params: vec![MirType::F32],
            param_modes: vec![ExternParamMode::Value],
            ret: MirType::F32,
            ..HostFnSig::default()
        });
    }

    let mut type_lookup = Vec::with_capacity(structs.len() + components.len());
    type_lookup.extend(structs.iter().cloned());
    type_lookup.extend(components.iter().cloned());

    for leaf in sync_leaf_fns() {
        extern_fns.push(HostFnSig {
            path: leaf.path.to_owned(),
            symbol: leaf.symbol.to_owned(),
            params: leaf
                .params
                .iter()
                .map(|p| parse_mir_type(p.type_name, &type_lookup))
                .collect(),
            param_modes: leaf
                .params
                .iter()
                .map(|p| match p.mode {
                    0 => ExternParamMode::Value,
                    1 => ExternParamMode::Ref,
                    _ => ExternParamMode::RefMut,
                })
                .collect(),
            ret: parse_mir_type(leaf.ret_type_name, &type_lookup),
            rust_import_path: Some(leaf.rust_import_path.to_owned()),
            required_feature: Some(format!("kalpa/{}", leaf.required_feature)),
        });
    }

    let mut extern_sets = Vec::new();
    let mut disabled_catalog = Vec::new();
    if let Some(reg) = world.get_resource::<KalpaHostRegistry>() {
        for entry in reg.entries() {
            let Some(meta) = &entry.host_meta else {
                continue;
            };
            let item_kind = match entry.kind {
                HandleKind::Component => HostItemKind::Component,
                HandleKind::Resource => {
                    if meta.is_opaque_res {
                        HostItemKind::OpaqueResource
                    } else {
                        HostItemKind::Resource
                    }
                }
                HandleKind::Event => HostItemKind::EntityEvent,
                HandleKind::Message => HostItemKind::Message,
                _ => continue,
            };
            let ty_schema = HostTypeSchema {
                name: entry.name.clone(),
                kind: item_kind,
                schema_hash: entry.schema_hash,
                size: if meta.is_opaque_res {
                    0
                } else {
                    entry.size as u32
                },
                align: if meta.is_opaque_res {
                    1
                } else {
                    entry.align as u32
                },
                readonly: meta.readonly,
                is_sparse: meta.is_sparse,
                fields: meta
                    .fields
                    .iter()
                    .map(|f| HostFieldSchema {
                        name: f.name.clone(),
                        ty: parse_mir_type(&f.type_name, &type_lookup),
                        offset: f.offset,
                        size: f.size,
                        align: f.align,
                        readonly: f.readonly,
                    })
                    .collect(),
                default_bytes: clean_default_bytes(entry),
                rust_import_path: meta.rust_import_path.clone(),
                rust_plugin_path: meta.rust_plugin_path.clone(),
                required_feature: meta.required_feature.clone(),
            };
            let track_in_lookup =
                matches!(item_kind, HostItemKind::Component | HostItemKind::Struct);
            let target_vec = match item_kind {
                HostItemKind::Component => &mut components,
                HostItemKind::Struct => &mut structs,
                HostItemKind::Resource | HostItemKind::OpaqueResource => &mut resources,
                HostItemKind::Event | HostItemKind::EntityEvent => &mut events,
                HostItemKind::Message => &mut messages,
                _ => continue,
            };
            if track_in_lookup {
                if let Some(existing) = type_lookup.iter_mut().find(|t| t.name == ty_schema.name) {
                    *existing = ty_schema.clone();
                } else {
                    type_lookup.push(ty_schema.clone());
                }
            }
            if let Some(existing) = target_vec.iter_mut().find(|t| t.name == ty_schema.name) {
                *existing = ty_schema;
            } else {
                target_vec.push(ty_schema);
            }
        }
        for leaf in reg.host_leaf_fns() {
            extern_fns.push(HostFnSig {
                path: leaf.path.clone(),
                symbol: leaf.symbol.to_owned(),
                params: leaf
                    .params
                    .iter()
                    .map(|(ty, _)| parse_mir_type(ty, &type_lookup))
                    .collect(),
                param_modes: leaf
                    .params
                    .iter()
                    .map(|(_, mode)| match mode {
                        0 => ExternParamMode::Value,
                        1 => ExternParamMode::Ref,
                        _ => ExternParamMode::RefMut,
                    })
                    .collect(),
                ret: parse_mir_type(&leaf.ret_type_name, &type_lookup),
                rust_import_path: leaf.rust_import_path.clone(),
                required_feature: leaf.required_feature.clone(),
            });
        }
        for set_name in reg.host_extern_sets() {
            if !extern_sets.iter().any(|s| s == set_name) {
                extern_sets.push(set_name.clone());
            }
        }
        for d in reg.disabled_catalog_entries() {
            disabled_catalog.push(DisabledFeatureSymbol {
                canonical_name: d.canonical_name.clone(),
                kind: match d.kind {
                    ManifestHostItemKind::Component => HostItemKind::Component,
                    ManifestHostItemKind::Struct => HostItemKind::Struct,
                    ManifestHostItemKind::Resource => HostItemKind::Resource,
                    ManifestHostItemKind::OpaqueResource => HostItemKind::OpaqueResource,
                    ManifestHostItemKind::Event => HostItemKind::Event,
                    ManifestHostItemKind::EntityEvent => HostItemKind::EntityEvent,
                    ManifestHostItemKind::Message => HostItemKind::Message,
                    ManifestHostItemKind::Set => HostItemKind::Set,
                    ManifestHostItemKind::ExternFn => HostItemKind::ExternFn,
                },
                required_feature: d.required_feature.clone(),
            });
        }
    }
    for (sym_name, kind, required_feature) in runtime_disabled_sync_catalog() {
        if !disabled_catalog
            .iter()
            .any(|d| d.canonical_name == sym_name)
        {
            disabled_catalog.push(DisabledFeatureSymbol {
                canonical_name: sym_name.to_owned(),
                kind: match kind {
                    ManifestHostItemKind::Component => HostItemKind::Component,
                    ManifestHostItemKind::Struct => HostItemKind::Struct,
                    ManifestHostItemKind::Resource => HostItemKind::Resource,
                    ManifestHostItemKind::OpaqueResource => HostItemKind::OpaqueResource,
                    ManifestHostItemKind::Event => HostItemKind::Event,
                    ManifestHostItemKind::EntityEvent => HostItemKind::EntityEvent,
                    ManifestHostItemKind::Message => HostItemKind::Message,
                    ManifestHostItemKind::Set => HostItemKind::Set,
                    ManifestHostItemKind::ExternFn => HostItemKind::ExternFn,
                },
                required_feature,
            });
        }
    }
    if let Some(ext_reg) = world.get_resource::<ExternalSetRegistry>() {
        for set_name in ext_reg.names() {
            if !extern_sets.iter().any(|s| s == set_name) {
                extern_sets.push(set_name.to_owned());
            }
        }
    }

    HostSchema {
        components,
        structs,
        resources,
        events,
        messages,
        extern_fns,
        extern_systems: Vec::new(),
        extern_sets,
        disabled_catalog,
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
        let compiled = kratu::compile_jit(&mir, &host_api_syms_for_world(world))?;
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
