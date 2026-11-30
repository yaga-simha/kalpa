//! Data-driven lookup tables for Kratu's built-in types, constants, math intrinsics, and methods.
//!
//! # Intent
//! Centralize Kratu v0.1's fixed built-in language surface area in one auditable module so
//! type resolution, constant evaluation, and expression checking never drift or duplicate
//! `match` ladders across `sema/`.
//!
//! # How It Delivers
//! Provides pure, zero-allocation lookup functions:
//! - `lookup_primitive_type`: maps scalar/vector/matrix/entity names (enforcing `E0103` on
//!   heap/pointer types and restricting `usize` to non-stored locals).
//! - `int_suffix_type` / `float_suffix_type`: maps `_u8`..`_f64` literal suffixes to `MirType`.
//! - `lookup_vec_const` / `lookup_vec_ctor` / `lookup_math_intrinsic`: resolves `vec3::UP`,
//!   `quat::IDENTITY`, vector splat/lane constructors, and the 12 pure math intrinsics.
//! - `lookup_gizmo_args` / `lookup_input_method` / `lookup_global_transform_method`: supplies
//!   signatures for `debug::gizmo_*`, `InputSnapshot`, and `GlobalTransform` helpers.
//! - `binary_op_class` / `binary_lhs_hint`: classifies binary operators (`Logic`, `Cmp`, `Arith`)
//!   uniformly for both `const_eval` and `expr`.
//!
//! # Constraints & Order of Operations
//! - **Minimal prelude:** Specialized math (`math::quat_from_euler`, `noise::fbm3`) is excluded
//!   here and must be imported explicitly via `extern fn`.
//! - **POD boundary (`stored` flag):** `lookup_primitive_type("usize", true)` returns
//!   `PrimitiveLookup::ForbiddenNonPod` (`E0103`), while `stored == false` allows `usize` for
//!   `.count()` / `.update()` / `.for_each()` counts and local bindings.
//!
//! # Outcomes
//! Keeps `mod.rs`, `const_eval.rs`, `layout.rs`, `check.rs`, and `expr.rs` aligned on one
//! source of truth for all Kratu built-in symbols and schedules (`VALID_SCHEDULES`).
//!
//! # Example
//! ```rust,ignore
//! assert_eq!(lookup_primitive_type("vec3", true), PrimitiveLookup::Known(MirType::Vec3));
//! assert_eq!(lookup_primitive_type("String", true), PrimitiveLookup::ForbiddenNonPod);
//! assert_eq!(lookup_primitive_type("usize", false), PrimitiveLookup::Known(MirType::Usize));
//! ```

use crate::mir::types::{
    GlobalTransformMethodKind, InputMethodKind, IntrinsicKind, MirConst, MirType,
};
use crate::syntax::SyntaxKind;

/// Result of looking up an unqualified primitive type name (e.g. `f32`, `vec3`, `String`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PrimitiveLookup {
    /// Built-in Kratu scalar, vector, matrix, or `Entity` type.
    Known(MirType),
    /// Heap-allocated or pointer-sized type forbidden in POD schemas (`E0103`).
    ForbiddenNonPod,
    /// Not a built-in primitive; caller should look up user-declared structs/enums.
    Unknown,
}

/// High-level semantic category of a binary operator, shared by constant eval and type checking.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BinOpClass {
    /// Boolean `&&` / `||` (expects `bool` operands, yields `bool`).
    Logic,
    /// Comparison `==`, `!=`, `<`, `<=`, `>`, `>=` (unconstrained operands, yields `bool`).
    Cmp,
    /// Arithmetic or bitwise operator (propagates expected type hint).
    Arith,
}

/// Classifies a `BinaryExpr` operator token into [`BinOpClass`].
pub(super) fn binary_op_class(op: Option<SyntaxKind>) -> BinOpClass {
    match op {
        Some(SyntaxKind::AndAnd | SyntaxKind::OrOr) => BinOpClass::Logic,
        Some(
            SyntaxKind::EqEq
            | SyntaxKind::Ne
            | SyntaxKind::Lt
            | SyntaxKind::Le
            | SyntaxKind::Gt
            | SyntaxKind::Ge,
        ) => BinOpClass::Cmp,
        _ => BinOpClass::Arith,
    }
}

/// Returns the expected-type hint passed to the left-hand side of a binary expression.
pub(super) fn binary_lhs_hint(class: BinOpClass, expected: &MirType) -> MirType {
    match class {
        BinOpClass::Logic => MirType::Bool,
        BinOpClass::Cmp => MirType::Unit,
        BinOpClass::Arith => expected.clone(),
    }
}

/// Built-in non-POD Rust types explicitly rejected with `E0103` in Kratu schemas.
const FORBIDDEN_NON_POD: &[&str] = &[
    "usize", "isize", "String", "str", "char", "Vec", "Box", "HashMap",
];

/// Standard Bevy schedules supported in `schedule <Name> { ... }` blocks.
pub(super) const VALID_SCHEDULES: &[&str] = &[
    "Startup",
    "PreUpdate",
    "Update",
    "FixedUpdate",
    "PostUpdate",
    "Last",
];

/// Resolves a primitive type name.
///
/// `usize` is allowed only in local variables / query sink results (`stored == false`) and is
/// rejected as non-POD (`E0103`) inside stored `struct`/`component`/`resource`/`event`/`message`
/// fields because its byte width varies across 32-bit vs 64-bit targets.
pub(super) fn lookup_primitive_type(name: &str, stored: bool) -> PrimitiveLookup {
    let ty = match name {
        "bool" => MirType::Bool,
        "u8" => MirType::U8,
        "i8" => MirType::I8,
        "u16" => MirType::U16,
        "i16" => MirType::I16,
        "u32" => MirType::U32,
        "i32" => MirType::I32,
        "u64" => MirType::U64,
        "i64" => MirType::I64,
        "f32" => MirType::F32,
        "f64" => MirType::F64,
        "vec2" => MirType::Vec2,
        "vec3" => MirType::Vec3,
        "vec4" => MirType::Vec4,
        "quat" => MirType::Quat,
        "mat4" => MirType::Mat4,
        "Entity" => MirType::Entity,
        "usize" if !stored => MirType::Usize,
        _ if FORBIDDEN_NON_POD.contains(&name) => return PrimitiveLookup::ForbiddenNonPod,
        _ => return PrimitiveLookup::Unknown,
    };
    PrimitiveLookup::Known(ty)
}

/// Maps an integer literal suffix (`_u8`..`_f64`) to its concrete [`MirType`].
pub(super) fn int_suffix_type(suf: &str) -> Option<MirType> {
    Some(match suf {
        "_u8" => MirType::U8,
        "_i8" => MirType::I8,
        "_u16" => MirType::U16,
        "_i16" => MirType::I16,
        "_u32" => MirType::U32,
        "_i32" => MirType::I32,
        "_u64" => MirType::U64,
        "_i64" => MirType::I64,
        "_f32" => MirType::F32,
        "_f64" => MirType::F64,
        _ => return None,
    })
}

/// Maps a float literal suffix (`_f32`, `_f64`) to its concrete [`MirType`].
pub(super) fn float_suffix_type(suf: &str) -> Option<MirType> {
    match suf {
        "_f32" => Some(MirType::F32),
        "_f64" => Some(MirType::F64),
        _ => None,
    }
}

/// Resolves built-in vector, quaternion, and matrix associated constants (`vec3::UP`, `quat::IDENTITY`, ...).
pub(super) fn lookup_vec_const(path: &str) -> Option<MirConst> {
    Some(match path {
        "vec2::ZERO" => MirConst::Vec2([0.0, 0.0]),
        "vec2::ONE" => MirConst::Vec2([1.0, 1.0]),
        "vec2::X" => MirConst::Vec2([1.0, 0.0]),
        "vec2::Y" => MirConst::Vec2([0.0, 1.0]),
        "vec3::ZERO" => MirConst::Vec3([0.0, 0.0, 0.0]),
        "vec3::ONE" => MirConst::Vec3([1.0, 1.0, 1.0]),
        "vec3::X" => MirConst::Vec3([1.0, 0.0, 0.0]),
        "vec3::Y" => MirConst::Vec3([0.0, 1.0, 0.0]),
        "vec3::Z" => MirConst::Vec3([0.0, 0.0, 1.0]),
        "vec3::UP" => MirConst::Vec3([0.0, 1.0, 0.0]),
        "vec4::ZERO" => MirConst::Vec4([0.0, 0.0, 0.0, 0.0]),
        "vec4::ONE" => MirConst::Vec4([1.0, 1.0, 1.0, 1.0]),
        "vec4::X" => MirConst::Vec4([1.0, 0.0, 0.0, 0.0]),
        "vec4::Y" => MirConst::Vec4([0.0, 1.0, 0.0, 0.0]),
        "vec4::Z" => MirConst::Vec4([0.0, 0.0, 1.0, 0.0]),
        "vec4::W" => MirConst::Vec4([0.0, 0.0, 0.0, 1.0]),
        "quat::IDENTITY" => MirConst::Quat([0.0, 0.0, 0.0, 1.0]),
        "mat4::IDENTITY" => MirConst::Mat4([
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]),
        _ => return None,
    })
}

/// Resolves a vector/quaternion constructor name (`vec2`, `vec3`, `vec4`, `quat`).
pub(super) fn lookup_vec_ctor(name: &str) -> Option<MirType> {
    Some(match name {
        "vec2" => MirType::Vec2,
        "vec3" => MirType::Vec3,
        "vec4" => MirType::Vec4,
        "quat" => MirType::Quat,
        _ => return None,
    })
}

/// Resolves the 12 built-in Kratu math intrinsics.
///
/// Specialized math (Euler quaternions, noise, RNG) is deliberately kept out of the prelude
/// and bound explicitly via `extern fn`.
pub(super) fn lookup_math_intrinsic(name: &str) -> Option<IntrinsicKind> {
    Some(match name {
        "abs" => IntrinsicKind::Abs,
        "min" => IntrinsicKind::Min,
        "max" => IntrinsicKind::Max,
        "clamp" => IntrinsicKind::Clamp,
        "mix" => IntrinsicKind::Mix,
        "sqrt" => IntrinsicKind::Sqrt,
        "sin" => IntrinsicKind::Sin,
        "cos" => IntrinsicKind::Cos,
        "dot" => IntrinsicKind::Dot,
        "cross" => IntrinsicKind::Cross,
        "length" => IntrinsicKind::Length,
        "normalize" => IntrinsicKind::Normalize,
        _ => return None,
    })
}

/// Returns the expected parameter types for a `debug::gizmo_*` dev-only draw call.
pub(super) fn lookup_gizmo_args(name: &str) -> Option<&'static [MirType]> {
    static LINE_OR_AABB: &[MirType] = &[MirType::Vec3, MirType::Vec3, MirType::Vec4];
    static SPHERE: &[MirType] = &[MirType::Vec3, MirType::F32, MirType::Vec4];
    match name {
        "gizmo_line" | "gizmo_aabb" => Some(LINE_OR_AABB),
        "gizmo_sphere" => Some(SPHERE),
        _ => None,
    }
}

/// Resolves built-in easing curve leaf functions (`ease::*`) to `(linker_symbol, params, ret)`.
pub(super) fn lookup_ease_leaf(path: &str) -> Option<(&'static str, &'static [MirType], MirType)> {
    static ONE_F32: &[MirType] = &[MirType::F32];
    let sym = match path {
        "ease::cubic_in_out" => "host_ease_cubic_in_out",
        "ease::quad_in_out" => "host_ease_quad_in_out",
        "ease::smoothstep" => "host_ease_smoothstep",
        "ease::elastic_out" => "host_ease_elastic_out",
        "ease::bounce_out" => "host_ease_bounce_out",
        "ease::back_out" => "host_ease_back_out",
        "ease::sine_in_out" => "host_ease_sine_in_out",
        "ease::expo_out" => "host_ease_expo_out",
        _ => return None,
    };
    Some((sym, ONE_F32, MirType::F32))
}

/// Resolves built-in read-only query methods on the host `InputSnapshot` resource.
pub(super) fn lookup_input_method(name: &str) -> Option<InputMethodKind> {
    Some(match name {
        "is_pressed" => InputMethodKind::IsPressed,
        "just_pressed" => InputMethodKind::JustPressed,
        "mouse_pressed" => InputMethodKind::MousePressed,
        "gamepad_left_stick" => InputMethodKind::GamepadLeftStick,
        "gamepad_right_stick" => InputMethodKind::GamepadRightStick,
        "gamepad_left_trigger" => InputMethodKind::GamepadLeftTrigger,
        "gamepad_right_trigger" => InputMethodKind::GamepadRightTrigger,
        "gamepad_pressed" => InputMethodKind::GamepadPressed,
        "gamepad_just_pressed" => InputMethodKind::GamepadJustPressed,
        _ => return None,
    })
}

/// Resolves built-in read-only accessor methods on Bevy's `GlobalTransform` component.
pub(super) fn lookup_global_transform_method(name: &str) -> Option<GlobalTransformMethodKind> {
    Some(match name {
        "translation" => GlobalTransformMethodKind::Translation,
        "forward" => GlobalTransformMethodKind::Forward,
        "right" => GlobalTransformMethodKind::Right,
        "up" => GlobalTransformMethodKind::Up,
        _ => return None,
    })
}

/// Maps a single vector swizzle letter (`x/y/z/w` or `r/g/b/a`) to its lane index (`0..=3`).
pub(super) fn swizzle_lane(b: u8) -> Option<u8> {
    match b {
        b'x' | b'r' => Some(0),
        b'y' | b'g' => Some(1),
        b'z' | b'b' => Some(2),
        b'w' | b'a' => Some(3),
        _ => None,
    }
}

/// Returns the number of `f32` lanes in a vector/quaternion type (`0` for non-vectors).
pub(super) fn vec_lanes(ty: &MirType) -> u8 {
    match ty {
        MirType::Vec2 => 2,
        MirType::Vec3 => 3,
        MirType::Vec4 | MirType::Quat => 4,
        _ => 0,
    }
}

/// Returns `true` if `ty` can be formatted inside Kratu's stack-buffered `info!`/`warn!`/`error!` logs.
pub(super) fn is_loggable_type(ty: &MirType) -> bool {
    matches!(
        ty,
        MirType::Bool
            | MirType::U8
            | MirType::I8
            | MirType::U16
            | MirType::I16
            | MirType::U32
            | MirType::I32
            | MirType::U64
            | MirType::I64
            | MirType::Usize
            | MirType::F32
            | MirType::F64
            | MirType::Vec2
            | MirType::Vec3
            | MirType::Vec4
            | MirType::Entity
            | MirType::InlineStr(_)
            | MirType::Enum { .. }
    )
}
