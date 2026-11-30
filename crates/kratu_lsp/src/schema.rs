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

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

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
        HostTypeSchema { name: $n.into(), schema_hash, size: $sz, align: $al, readonly: $ro, fields, default_bytes: db, ..HostTypeSchema::default() }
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

static DEFAULT_HOST_SCHEMA: OnceLock<HostSchema> = OnceLock::new();
static DEFAULT_HOST_SCHEMA_ARC: OnceLock<Arc<HostSchema>> = OnceLock::new();

/// Relative path under a workspace or crate root where `kalpa-dump-schemas` writes the host schema.
pub const SCHEMA_MANIFEST_REL_PATH: &str = ".kalpa/schema_manifest.json";

/// Returns a shared `'static` reference to the cached built-in Kalpa [`HostSchema`].
///
/// Constructing the schema (including layout hashes and `default_bytes`) happens at most once
/// per process via [`OnceLock`], so every [`crate::LspState::new`] reuses the same instance
/// with zero heap allocation.
pub fn cached_host_schema() -> &'static HostSchema {
    DEFAULT_HOST_SCHEMA.get_or_init(build_default_host_schema)
}

/// Returns a shared `Arc<HostSchema>` pointing to the cached built-in fallback schema.
pub fn cached_host_schema_arc() -> Arc<HostSchema> {
    Arc::clone(DEFAULT_HOST_SCHEMA_ARC.get_or_init(|| Arc::new(cached_host_schema().clone())))
}

/// Returns `true` when `schema` is pointer-identical to the cached built-in fallback [`HostSchema`].
#[inline]
pub(crate) fn is_default_cached_schema(schema: &HostSchema) -> bool {
    std::ptr::eq(schema, cached_host_schema())
        || DEFAULT_HOST_SCHEMA_ARC
            .get()
            .is_some_and(|arc| std::ptr::eq(schema, Arc::as_ptr(arc)))
}

/// Returns a cloned copy of the cached built-in Kalpa [`HostSchema`] for Kratu host types and
/// extern fns.
///
/// Prefer [`cached_host_schema`] on hot paths to avoid cloning.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn default_host_schema() -> HostSchema {
    cached_host_schema().clone()
}

/// Decodes a `file://` URI into a local filesystem [`PathBuf`], returning `None` for non-file URIs.
pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw = uri
        .strip_prefix("file://localhost")
        .or_else(|| uri.strip_prefix("file://"))?;
    let mut bytes = Vec::with_capacity(raw.len());
    let raw_bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < raw_bytes.len() {
        if raw_bytes[i] == b'%'
            && let Some(hi) = raw_bytes.get(i + 1).and_then(|&b| hex_nibble(b))
            && let Some(lo) = raw_bytes.get(i + 2).and_then(|&b| hex_nibble(b))
        {
            bytes.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        bytes.push(raw_bytes[i]);
        i += 1;
    }
    let decoded = String::from_utf8(bytes).ok()?;
    // Handle Windows-style `file:///C:/foo` -> `C:/foo` when present.
    let normalized = if decoded.starts_with('/')
        && decoded
            .as_bytes()
            .get(1)
            .is_some_and(u8::is_ascii_alphabetic)
        && decoded.as_bytes().get(2) == Some(&b':')
    {
        &decoded[1..]
    } else {
        decoded.as_str()
    };
    Some(PathBuf::from(normalized))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Discovers `.kalpa/schema_manifest.json` by walking upward from `start` through parent directories.
pub fn discover_manifest_from(start: &Path) -> Option<PathBuf> {
    let base = if start.is_dir() {
        start
    } else {
        start.parent().unwrap_or(start)
    };
    for ancestor in base.ancestors().take(32) {
        let candidate = ancestor.join(SCHEMA_MANIFEST_REL_PATH);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Mtime-cached `.kalpa/schema_manifest.json` loader with zero-allocation fallback to [`cached_host_schema`].
///
/// # Intent
/// Let `kratu-lsp` pick up project-specific host schemas (such as `avian3d`, `bevy_sprite`, or
/// custom `HostSchema` manifests dumped by `kalpa-dump-schemas`) without re-parsing JSON on
/// every `didChange` keystroke, preserving the `< 1 ms` latency SLA.
#[derive(Debug)]
pub struct ManifestSchemaCache {
    default_schema: Arc<HostSchema>,
    active_schema: Arc<HostSchema>,
    workspace_roots: Vec<PathBuf>,
    manifest_path: Option<PathBuf>,
    manifest_mtime: Option<SystemTime>,
    last_failed: Option<(PathBuf, SystemTime)>,
    dir_probe_cache: HashMap<PathBuf, Option<PathBuf>>,
    uri_probe_cache: HashMap<String, Option<PathBuf>>,
    load_count: u64,
    read_attempts: u64,
}

impl Default for ManifestSchemaCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ManifestSchemaCache {
    /// Creates a new cache initialized to [`cached_host_schema_arc`].
    pub fn new() -> Self {
        let default_schema = cached_host_schema_arc();
        Self {
            active_schema: Arc::clone(&default_schema),
            default_schema,
            workspace_roots: Vec::new(),
            manifest_path: None,
            manifest_mtime: None,
            last_failed: None,
            dir_probe_cache: HashMap::new(),
            uri_probe_cache: HashMap::new(),
            load_count: 0,
            read_attempts: 0,
        }
    }

    /// Updates workspace root directories discovered during LSP `initialize` and clears directory probe cache.
    pub fn set_workspace_roots(&mut self, roots: Vec<PathBuf>) {
        self.workspace_roots = roots;
        self.dir_probe_cache.clear();
        self.uri_probe_cache.clear();
    }

    /// Returns the currently active [`HostSchema`].
    pub fn active_schema(&self) -> &Arc<HostSchema> {
        &self.active_schema
    }

    /// Returns the path of the currently loaded `.kalpa/schema_manifest.json`, if any.
    pub fn active_manifest_path(&self) -> Option<&Path> {
        self.manifest_path.as_deref()
    }

    /// Returns the number of times a manifest JSON file was successfully parsed from disk.
    pub fn manifest_load_count(&self) -> u64 {
        self.load_count
    }

    /// Returns the total number of times disk reads/parses of a manifest file were attempted.
    pub fn manifest_read_attempts(&self) -> u64 {
        self.read_attempts
    }

    /// Resolves the [`HostSchema`] for `uri`, checking cached `mtime` and falling back to default when absent.
    ///
    /// When `reprobe_if_missing` is `false` (on hot `didChange` keystrokes), previously probed directories
    /// with no manifest return the cached fallback immediately without walking parent directories.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn resolve_for_uri(&mut self, uri: &str, reprobe_if_missing: bool) -> &Arc<HostSchema> {
        let discovered = if !reprobe_if_missing && let Some(cached) = self.uri_probe_cache.get(uri)
        {
            match cached {
                None => {
                    if self.manifest_path.is_some() || self.last_failed.is_some() {
                        self.active_schema = Arc::clone(&self.default_schema);
                        self.manifest_path = None;
                        self.manifest_mtime = None;
                        self.last_failed = None;
                    }
                    return &self.active_schema;
                }
                Some(path) => Some(path.clone()),
            }
        } else {
            let doc_dir = uri_to_path(uri).map(|p| {
                if p.is_dir() {
                    p
                } else {
                    p.parent().map_or_else(|| p.clone(), Path::to_path_buf)
                }
            });
            let probe_key = doc_dir.or_else(|| self.workspace_roots.first().cloned());

            let found = if let Some(dir) = probe_key {
                if !reprobe_if_missing && let Some(cached) = self.dir_probe_cache.get(&dir) {
                    cached.clone()
                } else {
                    let discovered = discover_manifest_from(&dir).or_else(|| {
                        self.workspace_roots
                            .iter()
                            .find_map(|root| discover_manifest_from(root))
                    });
                    self.dir_probe_cache.insert(dir, discovered.clone());
                    discovered
                }
            } else {
                None
            };
            if let Some(slot) = self.uri_probe_cache.get_mut(uri) {
                *slot = found.clone();
            } else {
                self.uri_probe_cache.insert(uri.to_owned(), found.clone());
            }
            found
        };

        if let Some(path) = discovered {
            let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
            if let Some(ts) = mtime {
                if self.manifest_path.as_ref() == Some(&path) && self.manifest_mtime == Some(ts) {
                    return &self.active_schema;
                }
                if self
                    .last_failed
                    .as_ref()
                    .is_some_and(|(p, t)| p == &path && *t == ts)
                {
                    return &self.active_schema;
                }
            }
            self.read_attempts += 1;
            match HostSchema::load_manifest(&path) {
                Ok(loaded) => {
                    self.active_schema = Arc::new(loaded);
                    self.manifest_path = Some(path);
                    self.manifest_mtime = mtime;
                    self.last_failed = None;
                    self.load_count += 1;
                }
                Err(_) => {
                    if let Some(ts) = mtime {
                        if self.manifest_path.as_ref() == Some(&path) {
                            // Corrupt manifest after a valid load: retain last-known-good schema
                            // and advance mtime so subsequent `didChange` calls hit the fast path.
                            self.manifest_mtime = Some(ts);
                        } else {
                            self.active_schema = Arc::clone(&self.default_schema);
                            self.manifest_path = None;
                            self.manifest_mtime = None;
                            self.last_failed = Some((path, ts));
                        }
                    } else {
                        // Manifest deleted or unreadable: clear probe cache and reset to default.
                        self.dir_probe_cache.clear();
                        self.uri_probe_cache.clear();
                        self.active_schema = Arc::clone(&self.default_schema);
                        self.manifest_path = None;
                        self.manifest_mtime = None;
                        self.last_failed = None;
                    }
                }
            }
        } else if self.manifest_path.is_some() || self.last_failed.is_some() {
            self.active_schema = Arc::clone(&self.default_schema);
            self.manifest_path = None;
            self.manifest_mtime = None;
            self.last_failed = None;
        }

        &self.active_schema
    }
}

fn build_default_host_schema() -> HostSchema {
    use MirType::*;
    #[allow(unused_imports)]
    use core::f32::consts::FRAC_PI_4;
    let ef = HostFnSig {
        path: "math::quat_from_euler".into(),
        symbol: "host_quat_from_euler".into(),
        params: vec![Vec3],
        param_modes: vec![ExternParamMode::Value],
        ret: Quat,
        ..HostFnSig::default()
    };
    HostSchema {
        components: vec![
            host_type!("Transform", 48, 16, false, 0, [translation: Vec3 => 0, rotation: Quat => 16, scale: Vec3 => 32], |b| write_f32s(b, 28, &[1.0; 4])),
            host_type!("GlobalTransform", 64, 16, true, 0, [], |_| {}),
            host_type!("SurfaceParams", 64, 4, false, 0, [base_color: Vec4 => 0, emissive: Vec4 => 16, metallic: F32 => 32, roughness: F32 => 36, unlit: U8 => 40, alpha_mode: U8 => 41, cull_mode: U8 => 42, shader_defs: U32 => 44, uv_scale: Vec2 => 48, uv_offset: Vec2 => 56], |b| { write_f32s(b, 0, &[1.0; 4]); write_f32s(b, 36, &[0.5]); write_f32s(b, 48, &[1.0, 1.0]); }),
            host_type!("ShaderUniforms", 128, 4, false, 0, [params: Array(Box::new(Vec4), 8) => 0], |_| {}),
            host_type!("SurfaceAssets", 792, 4, false, 0, [vert_shader: InlineStr(128) => 0, frag_shader: InlineStr(128) => 132, tex_paths: Array(Box::new(InlineStr(128)), 4) => 264], |_| {}),
            host_type!("MeshSource", 152, 4, false, 0, [kind: U8 => 0, dims: Vec4 => 4, path: InlineStr(128) => 20], |_| {}),
            host_type!("LightParams", 36, 4, false, 0, [color: Vec4 => 0, intensity: F32 => 16, range: F32 => 20, shadows_enabled: U8 => 24, kind: U8 => 25, inner_angle: F32 => 28, outer_angle: F32 => 32], |b| { write_f32s(b, 0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0]); b[24] = 1; write_f32s(b, 32, &[FRAC_PI_4]); }),
            host_type!("CameraParams", 48, 4, false, 0, [clear_color: Vec4 => 0, fov_deg: F32 => 16, near: F32 => 20, far: F32 => 24, active: U8 => 28, projection_mode: U8 => 29, hdr: U8 => 30, order: I8 => 31, ortho_scale: F32 => 32], |b| { write_f32s(b, 0, &[0.05, 0.05, 0.07, 1.0, 45.0, 0.1, 1000.0]); b[28] = 1; write_f32s(b, 32, &[1.0]); }),
            host_type!("EntityName", 68, 4, false, 0, [value: InlineStr(64) => 0], |_| {}),
            host_type!("DespawnOnExit", 8, 4, false, 0, [state: U32 => 0, variant: U32 => 4], |_| {}),
            host_type!("ChildOf", 8, 8, true, 0, [parent: Entity => 0], |_| {}),
        ],
        resources: vec![
            host_type!("FrameTime", 24, 8, true, 2, [dt: F32 => 0, fixed_dt: F32 => 4, elapsed: F64 => 8, frame: U64 => 16], |_| {}),
            host_type!("InputSnapshot", 128, 8, true, 2, [cursor_pos: Vec2 => 72, cursor_delta: Vec2 => 80, scroll_delta: Vec2 => 88, gamepad_left_stick: Vec2 => 96, gamepad_right_stick: Vec2 => 104, gamepad_left_trigger: F32 => 112, gamepad_right_trigger: F32 => 116, gamepad_buttons: U32 => 120, gamepad_just_pressed: U32 => 124], |_| {}),
            host_type!("TransformLayout", 24, 4, true, 2, [size: U32 => 0, align: U32 => 4, translation_offset: U32 => 8, rotation_offset: U32 => 12, scale_offset: U32 => 16], |b| for (d, v) in b.as_chunks_mut::<4>().0.iter_mut().zip([48u32, 16, 0, 16, 32]) { d.copy_from_slice(&v.to_le_bytes()); }),
        ],
        events: vec![],
        structs: vec![],
        messages: vec![host_type!("AppExit", 1, 1, false, 8, [code: U8 => 0], |_| {})],
        extern_fns: vec![ef],
        extern_systems: vec![],
        extern_sets: vec![],
        disabled_catalog: vec![],
    }
}
