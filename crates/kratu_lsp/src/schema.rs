//! Built-in default Kalpa [`HostSchema`] for `kratu-lsp` (zero Bevy/runtime deps).
//!
//! # Intent
//! Provide `kratu-lsp` with an exact, standalone mirror of the host ECS components, resources,
//! messages, and extern leaf functions exposed by `kalpa_sync` and `kalpa_runtime`—without linking
//! Bevy, `cranelift-jit`, or any runtime crate.
//!
//! # How It Delivers
//! [`default_host_schema`] uses the local `host_type!` macro and `write_f32s` helper to build
//! [`HostTypeSchema`] records with explicit byte sizes, alignments, field offsets,
//! `default_bytes` initializers, and deterministic layout hashes via [`compute_schema_hash`].
//!
//! # Constraints & Order of Operations
//! - **Zero Bevy/runtime dependencies:** Keep this module pure `kratu::mir` data so `kratu-lsp`
//!   starts instantaneously and stays free of Bevy/tokio/salsa bloat.
//! - **Layout parity:** Every field offset, size, alignment, and default byte pattern must match
//!   the host structs in `kalpa_sync` and `kalpa_runtime` (`build_host_schema`) so `kratu::sema`
//!   computes matching `schema_hash` values and hover tooltips display accurate byte layouts.
//!
//! # Outcomes
//! Enables sub-millisecond semantic validation, type checking, and `#[repr(C)]` layout hover
//! cards inside the editor while keeping the LSP binary minimal.
//!
//! # Examples
//!
//! ```rust,ignore
//! let schema = default_host_schema();
//! let parsed = kratu::parse(source);
//! let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)?;
//! ```

use kratu::mir::*;

/// Constructs a [`HostTypeSchema`] entry and computes its deterministic [`compute_schema_hash`].
///
/// # Intent
/// Eliminates repetitive boilerplate when declaring host POD components, resources, and messages
/// with explicit `#[repr(C)]` field offsets and non-zero default initializers.
///
/// # How It Delivers
/// Expands field tuples into `Vec<HostFieldSchema>`, mirrors them into `Vec<MirField>` for
/// layout hashing, allocates a zeroed `default_bytes` buffer of `$sz` bytes, runs the `$init`
/// closure to patch non-zero defaults (such as `Quat::IDENTITY` or alpha `1.0`), and returns
/// the populated [`HostTypeSchema`].
///
/// # Constraints & Order of Operations
/// Field offsets `$off` must already satisfy `$al` alignment and match the host Rust type layout.
macro_rules! host_type {
    ($n:expr, $sz:expr, $al:expr, $ro:expr, $fl:expr, [$($fn:ident : $ft:expr => $off:expr),* $(,)?], $init:expr) => {{
        let fields: Vec<HostFieldSchema> = vec![$(HostFieldSchema { name: stringify!($fn).into(), size: $ft.size(), align: $ft.align().min($al), ty: $ft, offset: $off, readonly: $ro }),*];
        let mfs: Vec<MirField> = fields.iter().map(|fl| MirField { name: fl.name.clone(), ty: fl.ty.clone(), offset: fl.offset, size: fl.size, align: fl.align, type_hash: fl.ty.type_hash(), type_tag: fl.ty.abi_field_tag().unwrap_or(0), is_padding: false }).collect();
        let mut db = vec![0u8; $sz as usize];
        ($init as fn(&mut [u8]))(&mut db);
        let schema_hash = compute_schema_hash($n, $sz, $al, $fl, &mfs);
        HostTypeSchema { name: $n.into(), schema_hash, size: $sz, align: $al, readonly: $ro, fields, default_bytes: db }
    }};
}

/// Writes a slice of `f32` values into `b` in little-endian order starting at byte offset `o`.
///
/// # Intent
/// Patches non-zero floating-point defaults (identity quaternion `w = 1.0`, scale `1.0`,
/// white `base_color`, default roughness/FOV/clip planes) into `HostTypeSchema::default_bytes`.
///
/// # Constraints & Order of Operations
/// Safely no-ops if `o` is out of bounds, and writes only complete 4-byte chunks via
/// `slice::as_chunks_mut::<4>`.
fn write_f32s(b: &mut [u8], o: usize, vs: &[f32]) {
    if let Some(s) = b.get_mut(o..) {
        for (d, v) in s.as_chunks_mut::<4>().0.iter_mut().zip(vs) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Returns the static built-in Kalpa [`HostSchema`] for Kratu host types and extern fns.
///
/// # Intent
/// Centralizes the host ECS vocabulary recognized by `kratu-lsp` when analyzing `.kratu` scripts
/// that use `extern component`, `extern resource`, `extern message`, and `extern fn`.
///
/// # How It Delivers
/// Populates:
/// - **Components:** `Transform`, `GlobalTransform`, `SurfaceParams`, `ShaderUniforms`,
///   `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, `EntityName`,
///   `DespawnOnExit`, and `ChildOf`.
/// - **Resources:** `FrameTime`, `InputSnapshot`, and `TransformLayout`.
/// - **Messages:** `AppExit`.
/// - **Extern functions:** `math::quat_from_euler` (`host_quat_from_euler`).
///
/// # Outcomes
/// Returns a complete [`HostSchema`] ready for `kratu::sema::analyze_with_warnings`, hover
/// inspection, and completion generation.
pub(crate) fn default_host_schema() -> HostSchema {
    use MirType::*;
    let ef = HostFnSig {
        path: "math::quat_from_euler".into(),
        symbol: "host_quat_from_euler".into(),
        params: vec![Vec3],
        ret: Quat,
    };
    HostSchema {
        components: vec![
            host_type!("Transform", 48, 16, false, 0, [translation: Vec3 => 0, rotation: Quat => 16, scale: Vec3 => 32], |b| write_f32s(b, 28, &[1.0; 4])),
            host_type!("GlobalTransform", 64, 16, true, 0, [], |_| {}),
            host_type!("SurfaceParams", 48, 4, false, 0, [base_color: Vec4 => 0, emissive: Vec4 => 16, metallic: F32 => 32, roughness: F32 => 36, unlit: U8 => 40, alpha_mode: U8 => 41, cull_mode: U8 => 42, shader_defs: U32 => 44], |b| { write_f32s(b, 0, &[1.0; 4]); write_f32s(b, 36, &[0.5]); }),
            host_type!("ShaderUniforms", 128, 4, false, 0, [params: Array(Box::new(Vec4), 8) => 0], |_| {}),
            host_type!("SurfaceAssets", 792, 4, false, 0, [vert_shader: InlineStr(128) => 0, frag_shader: InlineStr(128) => 132, tex_paths: Array(Box::new(InlineStr(128)), 4) => 264], |_| {}),
            host_type!("MeshSource", 152, 4, false, 0, [kind: U8 => 0, dims: Vec4 => 4, path: InlineStr(128) => 20], |_| {}),
            host_type!("LightParams", 28, 4, false, 0, [color: Vec4 => 0, intensity: F32 => 16, range: F32 => 20, shadows_enabled: U8 => 24, kind: U8 => 25], |b| { write_f32s(b, 0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0]); b[24] = 1; }),
            host_type!("CameraParams", 32, 4, false, 0, [clear_color: Vec4 => 0, fov_deg: F32 => 16, near: F32 => 20, far: F32 => 24, active: U8 => 28], |b| { write_f32s(b, 0, &[0.0, 0.0, 0.0, 1.0, 45.0, 0.1, 1000.0]); b[28] = 1; }),
            host_type!("EntityName", 68, 4, false, 0, [value: InlineStr(64) => 0], |_| {}),
            host_type!("DespawnOnExit", 8, 4, false, 0, [state: U32 => 0, variant: U32 => 4], |_| {}),
            host_type!("ChildOf", 8, 8, true, 0, [parent: Entity => 0], |_| {}),
        ],
        resources: vec![
            host_type!("FrameTime", 24, 8, true, 2, [dt: F32 => 0, fixed_dt: F32 => 4, elapsed: F64 => 8, frame: U64 => 16], |_| {}),
            host_type!("InputSnapshot", 96, 8, true, 2, [cursor_pos: Vec2 => 72, cursor_delta: Vec2 => 80, scroll_delta: Vec2 => 88], |_| {}),
            host_type!("TransformLayout", 24, 4, true, 2, [size: U32 => 0, align: U32 => 4, translation_offset: U32 => 8, rotation_offset: U32 => 12, scale_offset: U32 => 16], |b| for (d, v) in b.as_chunks_mut::<4>().0.iter_mut().zip([48u32, 16, 0, 16, 32]) { d.copy_from_slice(&v.to_le_bytes()); }),
        ],
        events: vec![],
        messages: vec![host_type!("AppExit", 1, 1, false, 8, [code: U8 => 0], |_| {})],
        extern_fns: vec![ef],
        extern_systems: vec![],
        extern_sets: vec![],
    }
}
