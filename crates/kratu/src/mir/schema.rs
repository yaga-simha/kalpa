//! Canonical built-in Kalpa/Bevy [`HostSchema`] (zero Bevy/runtime dependencies).
//!
//! # Intent
//! Provide a single-source-of-truth, Bevy-independent [`HostSchema`] describing all built-in
//! Kalpa/Bevy host components, resources, messages, and direct-linked leaf functions exposed by
//! `kalpa_sync` and `kalpa_runtime`—usable by the `kratu` CLI, `kratu-lsp`, tests, and
//! offline tooling without linking Bevy or any runtime crate.
//!
//! # How It Delivers
//! [`standard_host_schema`] (and its convenience alias [`HostSchema::standard`]) constructs
//! [`HostTypeSchema`] records with exact `#[repr(C)]` byte sizes, alignments, field offsets,
//! non-zero `default_bytes` initializers, and deterministic layout hashes via
//! [`compute_schema_hash`].
//!
//! # Constraints & Order of Operations
//! - **Zero `bevy*` dependencies & `#![forbid(unsafe_code)]`:** Pure MIR metadata only.
//! - **Zero non-test panics:** All default-byte patching uses bounds-checked slices (`get_mut`).
//! - **Layout parity:** Every size, alignment, field offset, and default byte pattern matches
//!   `kalpa_sync` and `kalpa_runtime::build_host_schema`.
//!
//! # Outcomes
//! Enables standalone semantic analysis, JIT compilation, and Bevy Rust transpilation of `.kratu`
//! scripts targeting standard Kalpa/Bevy host bindings out of the box.
//!
//! # Example
//! ```
//! let schema = kratu::HostSchema::standard();
//! assert!(schema.components.iter().any(|c| c.name == "Transform" && c.size == 48 && c.align == 16));
//! ```

use crate::backend_types::HOST_QUAT_FROM_EULER_SYM;
use crate::mir::{
    HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirField, MirType, compute_schema_hash,
};

/// ABI flag for dense host components (`COMP_FLAG_DENSE`).
const HOST_FLAG_COMPONENT: u32 = 0;
/// ABI flag for host resources (`COMP_FLAG_RESOURCE`).
const HOST_FLAG_RESOURCE: u32 = 2;
/// ABI flag for host messages (`COMP_FLAG_MESSAGE`).
const HOST_FLAG_MESSAGE: u32 = 8;

/// Constructs a [`HostTypeSchema`] entry and computes its deterministic [`compute_schema_hash`].
macro_rules! host_type {
    (
        $name:expr,
        $size:expr,
        $align:expr,
        $readonly:expr,
        $flags:expr,
        [$($fname:ident : $fty:expr => $foff:expr),* $(,)?],
        $init:expr
    ) => {{
        let fields: Vec<HostFieldSchema> = vec![
            $(
                HostFieldSchema {
                    name: stringify!($fname).into(),
                    size: $fty.size(),
                    align: $fty.align().min($align),
                    ty: $fty,
                    offset: $foff,
                    readonly: $readonly,
                }
            ),*
        ];
        let mir_fields: Vec<MirField> = fields
            .iter()
            .map(|fl| MirField {
                name: fl.name.clone(),
                ty: fl.ty.clone(),
                offset: fl.offset,
                size: fl.size,
                align: fl.align,
                type_hash: fl.ty.type_hash(),
                type_tag: fl.ty.abi_field_tag().unwrap_or(0),
                is_padding: false,
            })
            .collect();
        let mut default_bytes = vec![0u8; $size as usize];
        ($init as fn(&mut [u8]))(&mut default_bytes);
        let schema_hash = compute_schema_hash($name, $size, $align, $flags, &mir_fields);
        HostTypeSchema {
            name: $name.into(),
            schema_hash,
            size: $size,
            align: $align,
            readonly: $readonly,
            fields,
            default_bytes,
        }
    }};
}

/// Writes `values` in little-endian order into `buf` starting at byte `offset` (panic-free).
fn write_f32s(buf: &mut [u8], offset: usize, values: &[f32]) {
    if let Some(slice) = buf.get_mut(offset..) {
        for (dst, val) in slice.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }
}

/// Writes `values` in little-endian order into `buf` starting at byte `offset` (panic-free).
fn write_u32s(buf: &mut [u8], offset: usize, values: &[u32]) {
    if let Some(slice) = buf.get_mut(offset..) {
        for (dst, val) in slice.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }
}

/// Writes a single byte into `buf` at `offset` if in bounds (panic-free).
fn write_u8(buf: &mut [u8], offset: usize, value: u8) {
    if let Some(slot) = buf.get_mut(offset) {
        *slot = value;
    }
}

/// Returns the canonical built-in Kalpa/Bevy [`HostSchema`].
///
/// # Intent
/// Provide every built-in host component, resource, message, and direct-linked leaf function
/// recognized by standard Kalpa runtimes without requiring a live Bevy `World`.
///
/// # How It Delivers
/// Populates:
/// - **Components (11):** `Transform`, `GlobalTransform`, `SurfaceParams`, `ShaderUniforms`,
///   `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, `EntityName`,
///   `DespawnOnExit`, and `ChildOf`.
/// - **Resources (3):** `FrameTime`, `InputSnapshot`, and `TransformLayout`.
/// - **Messages (1):** `AppExit`.
/// - **Extern functions (1):** `math::quat_from_euler` (`host_quat_from_euler`).
///
/// # Outcomes
/// Returns a fully populated [`HostSchema`] ready for [`crate::analyze`].
pub fn standard_host_schema() -> HostSchema {
    use MirType::*;

    HostSchema {
        components: vec![
            // Transform::IDENTITY: rotation.w = 1.0 (@28), scale = [1.0, 1.0, 1.0] (@32..44)
            host_type!(
                "Transform",
                48,
                16,
                false,
                HOST_FLAG_COMPONENT,
                [translation: Vec3 => 0, rotation: Quat => 16, scale: Vec3 => 32],
                |b| write_f32s(b, 28, &[1.0; 4])
            ),
            host_type!(
                "GlobalTransform",
                64,
                16,
                true,
                HOST_FLAG_COMPONENT,
                [],
                |_| {}
            ),
            // SurfaceParams::default(): base_color = [1, 1, 1, 1] (@0..16), roughness = 0.5 (@36)
            host_type!(
                "SurfaceParams",
                48,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [
                    base_color: Vec4 => 0,
                    emissive: Vec4 => 16,
                    metallic: F32 => 32,
                    roughness: F32 => 36,
                    unlit: U8 => 40,
                    alpha_mode: U8 => 41,
                    cull_mode: U8 => 42,
                    shader_defs: U32 => 44,
                ],
                |b| {
                    write_f32s(b, 0, &[1.0; 4]);
                    write_f32s(b, 36, &[0.5]);
                }
            ),
            host_type!(
                "ShaderUniforms",
                128,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [params: Array(Box::new(Vec4), 8) => 0],
                |_| {}
            ),
            host_type!(
                "SurfaceAssets",
                792,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [
                    vert_shader: InlineStr(128) => 0,
                    frag_shader: InlineStr(128) => 132,
                    tex_paths: Array(Box::new(InlineStr(128)), 4) => 264,
                ],
                |_| {}
            ),
            host_type!(
                "MeshSource",
                152,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [kind: U8 => 0, dims: Vec4 => 4, path: InlineStr(128) => 20],
                |_| {}
            ),
            // LightParams::default(): color = [1, 1, 1, 1], intensity = 1000.0, range = 20.0, shadows_enabled = 1
            host_type!(
                "LightParams",
                28,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [
                    color: Vec4 => 0,
                    intensity: F32 => 16,
                    range: F32 => 20,
                    shadows_enabled: U8 => 24,
                    kind: U8 => 25,
                ],
                |b| {
                    write_f32s(b, 0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0]);
                    write_u8(b, 24, 1);
                }
            ),
            // CameraParams::default(): clear_color = [0, 0, 0, 1], fov_deg = 45.0, near = 0.1, far = 1000.0, active = 1
            host_type!(
                "CameraParams",
                32,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [
                    clear_color: Vec4 => 0,
                    fov_deg: F32 => 16,
                    near: F32 => 20,
                    far: F32 => 24,
                    active: U8 => 28,
                ],
                |b| {
                    write_f32s(b, 0, &[0.0, 0.0, 0.0, 1.0, 45.0, 0.1, 1000.0]);
                    write_u8(b, 28, 1);
                }
            ),
            host_type!(
                "EntityName",
                68,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [value: InlineStr(64) => 0],
                |_| {}
            ),
            host_type!(
                "DespawnOnExit",
                8,
                4,
                false,
                HOST_FLAG_COMPONENT,
                [state: U32 => 0, variant: U32 => 4],
                |_| {}
            ),
            host_type!(
                "ChildOf",
                8,
                8,
                true,
                HOST_FLAG_COMPONENT,
                [parent: Entity => 0],
                |_| {}
            ),
        ],
        resources: vec![
            host_type!(
                "FrameTime",
                24,
                8,
                true,
                HOST_FLAG_RESOURCE,
                [dt: F32 => 0, fixed_dt: F32 => 4, elapsed: F64 => 8, frame: U64 => 16],
                |_| {}
            ),
            host_type!(
                "InputSnapshot",
                96,
                8,
                true,
                HOST_FLAG_RESOURCE,
                [cursor_pos: Vec2 => 72, cursor_delta: Vec2 => 80, scroll_delta: Vec2 => 88],
                |_| {}
            ),
            host_type!(
                "TransformLayout",
                24,
                4,
                true,
                HOST_FLAG_RESOURCE,
                [
                    size: U32 => 0,
                    align: U32 => 4,
                    translation_offset: U32 => 8,
                    rotation_offset: U32 => 12,
                    scale_offset: U32 => 16,
                ],
                |b| write_u32s(b, 0, &[48, 16, 0, 16, 32])
            ),
        ],
        events: Vec::new(),
        messages: vec![host_type!(
            "AppExit",
            1,
            1,
            false,
            HOST_FLAG_MESSAGE,
            [code: U8 => 0],
            |_| {}
        )],
        extern_fns: vec![HostFnSig {
            path: "math::quat_from_euler".into(),
            symbol: HOST_QUAT_FROM_EULER_SYM.into(),
            params: vec![Vec3],
            ret: Quat,
        }],
        extern_systems: Vec::new(),
        extern_sets: Vec::new(),
    }
}

impl HostSchema {
    /// Returns the canonical built-in Kalpa/Bevy [`HostSchema`].
    ///
    /// Equivalent to calling [`standard_host_schema`].
    pub fn standard() -> Self {
        standard_host_schema()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_type<'a>(list: &'a [HostTypeSchema], name: &str) -> &'a HostTypeSchema {
        list.iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing host type `{name}`"))
    }

    #[test]
    fn standard_schema_matches_function_and_layouts() {
        let schema = HostSchema::standard();
        assert_eq!(schema, standard_host_schema());

        let expected_components = [
            ("Transform", 48, 16, false),
            ("GlobalTransform", 64, 16, true),
            ("SurfaceParams", 48, 4, false),
            ("ShaderUniforms", 128, 4, false),
            ("SurfaceAssets", 792, 4, false),
            ("MeshSource", 152, 4, false),
            ("LightParams", 28, 4, false),
            ("CameraParams", 32, 4, false),
            ("EntityName", 68, 4, false),
            ("DespawnOnExit", 8, 4, false),
            ("ChildOf", 8, 8, true),
        ];
        assert_eq!(schema.components.len(), expected_components.len());
        for (name, size, align, readonly) in expected_components {
            let ty = find_type(&schema.components, name);
            assert_eq!(ty.size, size, "{name} size");
            assert_eq!(ty.align, align, "{name} align");
            assert_eq!(ty.readonly, readonly, "{name} readonly");
            assert_eq!(
                ty.default_bytes.len(),
                size as usize,
                "{name} default_bytes len"
            );
            assert_ne!(ty.schema_hash, 0, "{name} schema_hash");
        }

        let expected_resources = [
            ("FrameTime", 24, 8, true),
            ("InputSnapshot", 96, 8, true),
            ("TransformLayout", 24, 4, true),
        ];
        assert_eq!(schema.resources.len(), expected_resources.len());
        for (name, size, align, readonly) in expected_resources {
            let ty = find_type(&schema.resources, name);
            assert_eq!(ty.size, size, "{name} size");
            assert_eq!(ty.align, align, "{name} align");
            assert_eq!(ty.readonly, readonly, "{name} readonly");
            assert_eq!(
                ty.default_bytes.len(),
                size as usize,
                "{name} default_bytes len"
            );
            assert_ne!(ty.schema_hash, 0, "{name} schema_hash");
        }

        let app_exit = find_type(&schema.messages, "AppExit");
        assert_eq!(
            (app_exit.size, app_exit.align, app_exit.readonly),
            (1, 1, false)
        );
        assert_ne!(app_exit.schema_hash, 0);

        assert_eq!(schema.extern_fns.len(), 1);
        assert_eq!(schema.extern_fns[0].path, "math::quat_from_euler");
        assert_eq!(schema.extern_fns[0].symbol, HOST_QUAT_FROM_EULER_SYM);
    }

    #[test]
    fn standard_schema_default_bytes_match_canonical_initializers() {
        let schema = HostSchema::standard();

        let tf = find_type(&schema.components, "Transform");
        assert_eq!(&tf.default_bytes[28..32], &1.0_f32.to_le_bytes()); // rotation.w
        assert_eq!(&tf.default_bytes[32..36], &1.0_f32.to_le_bytes()); // scale.x
        assert_eq!(&tf.default_bytes[36..40], &1.0_f32.to_le_bytes()); // scale.y
        assert_eq!(&tf.default_bytes[40..44], &1.0_f32.to_le_bytes()); // scale.z

        let sp = find_type(&schema.components, "SurfaceParams");
        assert_eq!(&sp.default_bytes[0..4], &1.0_f32.to_le_bytes()); // base_color.r
        assert_eq!(&sp.default_bytes[12..16], &1.0_f32.to_le_bytes()); // base_color.a
        assert_eq!(&sp.default_bytes[36..40], &0.5_f32.to_le_bytes()); // roughness

        let lp = find_type(&schema.components, "LightParams");
        assert_eq!(&lp.default_bytes[16..20], &1000.0_f32.to_le_bytes()); // intensity
        assert_eq!(lp.default_bytes[24], 1); // shadows_enabled

        let cp = find_type(&schema.components, "CameraParams");
        assert_eq!(&cp.default_bytes[16..20], &45.0_f32.to_le_bytes()); // fov_deg
        assert_eq!(cp.default_bytes[28], 1); // active

        let tl = find_type(&schema.resources, "TransformLayout");
        assert_eq!(&tl.default_bytes[0..4], &48_u32.to_le_bytes());
        assert_eq!(&tl.default_bytes[4..8], &16_u32.to_le_bytes());
        assert_eq!(&tl.default_bytes[12..16], &16_u32.to_le_bytes());
        assert_eq!(&tl.default_bytes[16..20], &32_u32.to_le_bytes());
    }

    #[test]
    fn cube_sandbox_script_analyzes_cleanly_with_standard_schema() {
        const CUBE_SCRIPT: &str =
            include_str!("../../../../examples/sandbox/assets/scripts/cube.kratu");

        let parsed = crate::parse(CUBE_SCRIPT);
        assert!(
            parsed.diagnostics.is_empty(),
            "unexpected parse diagnostics: {:#?}",
            parsed.diagnostics
        );

        let (mir, warnings) = crate::sema::analyze_with_warnings(&parsed, &HostSchema::standard())
            .expect("cube.kratu should analyze cleanly against HostSchema::standard()");
        assert!(
            warnings.is_empty(),
            "unexpected sema warnings: {warnings:#?}"
        );
        assert_eq!(mir.name, "sandbox::cube");
    }
}
