//! Frozen Host Schema and Mid-Level Intermediate Representation (MIR) types.
//!
//! # Intent
//! Define the single canonical data contract between Kratu's frontend (`sema`, `mir::lower`),
//! middle-end (`mir::passes`), backends (`jit`, `transpile`), and `kalpa_runtime`—with
//! **zero `bevy*` dependencies** and **`#![forbid(unsafe_code)]`**.
//!
//! # How It Delivers
//! Every type here is pure, self-contained POD-friendly metadata:
//! - [`HostSchema`] / [`HostTypeSchema`] / [`HostFnSig`]: describes Bevy host components,
//!   resources, events, messages, and direct-linked leaf functions.
//! - [`MirType`] / [`OptionLayout`]: encodes Kratu's C-ABI layouts (`#[repr(C)]`, `12 B` `vec3`,
//!   `16 B` `vec4`/`quat`, and 4 deterministic `Option<T>` encodings).
//! - [`MirModule`], [`MirSystem`], [`MirObserver`], [`MirQueryChain`], [`MirSpawn`],
//!   [`MirStmt`], and [`MirExpr`]: represent lowered, pass-optimized programs.
//!
//! # Constraints & Order of Operations
//! - **Exact `#[repr(C)]` parity:** `MirType::layout()` and `compute_schema_hash()` must remain
//!   in lockstep with `kalpa_abi` and `kalpa_sync` so JIT memory reads/writes match Bevy columns.
//! - **Query-table synchronization:** Whenever a pass mutates an embedded `MirStmt::QueryChain` or
//!   `MirExpr::QueryExpr`, it must keep `MirSystem::queries[q.query_idx]` synchronized.
//!
//! # Outcomes
//! Allows `kratu` to compile and test MIR + JIT + Rust transpilation independently of Bevy while
//! guaranteeing identical ABI layout hashes at runtime.
//!
//! # Example
//! ```
//! use kratu::mir::{MirType, OptionLayout};
//!
//! assert_eq!(MirType::Vec3.layout(), (12, 4));
//! assert_eq!(
//!     MirType::Option(Box::new(MirType::Entity)).option_layout(),
//!     Some(OptionLayout::EntityNiche)
//! );
//! ```
//!
//! # Reference Manual for Junior Engineers
//!
//! ## 1. POD Type Layouts (`MirType::layout`)
//! Kratu's stored types match `#[repr(C)]` and `glam` 64-bit ABI layouts byte-for-byte so JIT
//! systems read and mutate live Bevy archetype columns with zero marshaling copies:
//!
//! | Kratu Type | Size / Align | Notes |
//! |---|---|---|
//! | `bool`, `u8`, `i8`, `enum` | `1 B / 1 B` | `bool` is `0`/`1` across C ABI; `enum` is `#[repr(u8)]` |
//! | `u16`, `i16` | `2 B / 2 B` | |
//! | `u32`, `i32`, `f32` | `4 B / 4 B` | Unsuffixed ints default to `i32`, floats to `f32` |
//! | `u64`, `i64`, `f64`, `Entity` | `8 B / 8 B` | `Entity` == `kalpa_abi::EntityBits(u64)` (`0` = invalid) |
//! | `usize` | `8 B / 8 B` | Query counts / locals ONLY — banned in stored POD (`E0103`) |
//! | `vec2` / `vec3` | `8 B / 4 B`, `12 B / 4 B` | **Watch out:** `vec3` is 12 B (NOT 16 B) — load/store as `8 B + 4 B`! |
//! | `vec4`, `quat` / `mat4` | `16 B / 16 B`, `64 B / 16 B` | 16-byte SIMD aligned; `mat4` is column-major |
//! | `InlineStr<N>` | `(4 + N) B / 4 B` | `N % 4 == 0` enforced (`E0104`) -> zero padding |
//! | `[T; N]` | `(size(T) * N) / align(T)` | Fixed-length inline array |
//!
//! ## 2. `Option<T>` Physical ABI Layouts (`OptionLayout`)
//! Rust's `Option<T>` has an unspecified `#[repr(Rust)]` layout, so Kratu defines four exact
//! C-ABI physical encodings inside JIT code:
//!
//! ```text
//! Option<Entity>  -> OptionLayout::EntityNiche : 8 B / 8 B   (0_u64 == None; non-zero == EntityBits)
//! Option<bool>    -> OptionLayout::BoolNiche   : 1 B / 1 B   (0 = Some(false), 1 = Some(true), 2 = None)
//! Option<Enum>    -> OptionLayout::EnumNiche   : 1 B / 1 B   (0..=254 = Some(v), 255 = None; E0105 bans 255)
//! Option<T> other -> OptionLayout::PodTag      : #[repr(C)] struct PodOption<T> {
//!                                                    is_some: u8,          // offset 0 (0 = None, 1 = Some)
//!                                                    _pad: [u8; align-1],  // zeroed padding
//!                                                    value: T,             // offset = align_up(1, align(T))
//!                                                }
//!   Examples: Option<f32>  => (size: 8,  align: 4,  value_offset: 4)
//!             Option<vec3> => (size: 16, align: 4,  value_offset: 4)
//!             Option<vec4> => (size: 32, align: 16, value_offset: 16)
//! ```
//!
//! ## 3. `MirQueryChain` Fluent Cascade & `ChunkView` Mapping
//! A fluent Kratu chain such as:
//! ```text
//! query(e: Entity, tf: &mut Transform, vel: &Velocity, sh: ?&mut Shield)
//!     .with<Alive>()
//!     .changed<Velocity>()
//!     .filter(|c| c.vel.x > 0.0)
//!     .probe("move")
//!     .update(|c| { c.tf.translation += c.vel.v; })
//! ```
//! lowers into a single [`MirQueryChain`] executed via `KalpaHostApi` Slot 2 (`for_each_chunk`):
//! - **`query_idx`:** Indexes `MirSystem::queries` / `SystemDesc.queries` (kept distinct between
//!   outer queries and nested `.entity(id)` queries so column indices never collide).
//! - **`term_idx` vs. `col_idx`:** Every non-`Entity` term has a `term_idx` in `QueryDesc.terms`.
//!   Only data-carrying terms (`Read`, `Write`, `OptRead`, `OptWrite`, `Changed`, `Added`) get a
//!   `col_idx` (`0..=62`) in `ChunkView.cols`; filter-only `With`/`Without` terms have
//!   `col_idx == None`. Bit `63` of `ChunkCallbackFn -> u64` is reserved for `CHUNK_STOP` (`.any`).
//! - **Selective Dirtying (Pass 2):** Mutable columns written inside `.update(...)` appear in
//!   [`MirSink::Update::selective_dirty_cols`]; JIT stamps `changed_ticks[row] = this_run_tick`
//!   only on rows that actually execute a write and returns the OR of dirty column bits `0..=62`
//!   so `kalpa_runtime` bumps Bevy `0.20.1` `Column::get_summary_tick()` once per dirty chunk.
//! - **Messages (`is_message == true`):** `messages<M>()` reuses the exact same `MirQueryChain`
//!   machinery with `QUERY_KIND_MESSAGE` over host-managed `DynamicMessageQueue` slices.
//!
//! ## 4. `TempSlot` Tree Indexing for `spawn { ... children [ ... ] }`
//! `CmdBuf` replays commands in one linear forward pass with zero heap pointers. To wire nested
//! `children [ spawn { ... } ]` via `ChildOf`, Pass 4 walks each [`MirSpawn`] tree pre-order and
//! assigns any parent that has `children` a 1-based `temp_slot: Some(k)` (`1, 2, ...`):
//!
//! ```text
//! spawn { Transform {..}, children [          <-- temp_slot = Some(1), parent = ENTITY_REF_ROOT
//!     spawn { Transform {..}, children [      <-- temp_slot = Some(2), parent = ENTITY_REF_TEMP(1)
//!         spawn { MeshSource {..} },          <-- temp_slot = None,    parent = ENTITY_REF_TEMP(2)
//!     ] },
//! ] }
//! ```
//! During `CmdBuf` replay, each `CmdOpcode::Spawn` with `temp_slot = k` records its newly spawned
//! `Entity` in `temp_table[k - 1]`, allowing subsequent child `Spawn` records to look up their
//! parent in `O(1)` via `ENTITY_REF_TEMP`.

use kalpa_abi::{
    FIELD_TYPE_ARRAY, FIELD_TYPE_BOOL, FIELD_TYPE_ENTITY, FIELD_TYPE_ENUM, FIELD_TYPE_F32,
    FIELD_TYPE_F64, FIELD_TYPE_I8, FIELD_TYPE_I16, FIELD_TYPE_I32, FIELD_TYPE_I64,
    FIELD_TYPE_INLINE_STR, FIELD_TYPE_MAT4, FIELD_TYPE_OPTION, FIELD_TYPE_QUAT, FIELD_TYPE_STRUCT,
    FIELD_TYPE_U8, FIELD_TYPE_U16, FIELD_TYPE_U32, FIELD_TYPE_U64, FIELD_TYPE_VEC2,
    FIELD_TYPE_VEC3, FIELD_TYPE_VEC4,
};
use serde::{Deserialize, Serialize};

/// Standard 64-bit FNV-1a offset basis (`0xcbf29ce484222325`).
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// Standard 64-bit FNV-1a prime (`0x00000100000001b3`).
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Mixes `bytes` into a running 64-bit FNV-1a hash accumulator (`const`-compatible).
const fn fnv1a_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    hash
}

/// FNV-1a 64-bit hash helper for canonical `FieldDesc::type_hash` and `ComponentDesc::schema_hash`.
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_extend(FNV1A_OFFSET_BASIS, bytes)
}

/// Rounds `offset` up to the next multiple of `align` (`align` must be a power of two, or `<= 1`).
pub const fn align_up(offset: u32, align: u32) -> u32 {
    if align <= 1 {
        return offset;
    }
    let mask = align - 1;
    (offset + mask) & !mask
}

/// Computes canonical 64-bit `ComponentDesc::schema_hash` from name, layout, flags, and logical fields.
///
/// Compiler-inserted `_kalpa_pad_N` fields (`is_padding == true`) are excluded so schema hashes
/// depend strictly on logical field names, recursive `type_hash`, byte offsets, and sizes.
pub fn compute_schema_hash(
    canonical_name: &str,
    size: u32,
    align: u32,
    flags: u32,
    fields: &[MirField],
) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_extend(h, canonical_name.as_bytes());
    h = fnv1a_extend(h, &size.to_le_bytes());
    h = fnv1a_extend(h, &align.to_le_bytes());
    h = fnv1a_extend(h, &flags.to_le_bytes());
    for f in fields {
        if f.is_padding {
            continue;
        }
        h = fnv1a_extend(h, f.name.as_bytes());
        h = fnv1a_extend(h, &f.type_hash.to_le_bytes());
        h = fnv1a_extend(h, &f.offset.to_le_bytes());
        h = fnv1a_extend(h, &f.size.to_le_bytes());
    }
    h
}

/// Maps a Kratu `Key::*` variant name to its bit index in `InputSnapshot::keys_down` / `keys_just_pressed`.
pub fn kratu_key_bit(name: &str) -> Option<u32> {
    let idx = match name {
        "A" => 0,
        "B" => 1,
        "C" => 2,
        "D" => 3,
        "E" => 4,
        "F" => 5,
        "G" => 6,
        "H" => 7,
        "I" => 8,
        "J" => 9,
        "K" => 10,
        "L" => 11,
        "M" => 12,
        "N" => 13,
        "O" => 14,
        "P" => 15,
        "Q" => 16,
        "R" => 17,
        "S" => 18,
        "T" => 19,
        "U" => 20,
        "V" => 21,
        "W" => 22,
        "X" => 23,
        "Y" => 24,
        "Z" => 25,
        "Digit0" => 26,
        "Digit1" => 27,
        "Digit2" => 28,
        "Digit3" => 29,
        "Digit4" => 30,
        "Digit5" => 31,
        "Digit6" => 32,
        "Digit7" => 33,
        "Digit8" => 34,
        "Digit9" => 35,
        "Up" | "ArrowUp" => 36,
        "Down" | "ArrowDown" => 37,
        "Left" | "ArrowLeft" => 38,
        "Right" | "ArrowRight" => 39,
        "Space" => 40,
        "Enter" => 41,
        "Escape" => 42,
        "Backspace" => 43,
        "Tab" => 44,
        "ShiftLeft" => 45,
        "ShiftRight" => 46,
        "ControlLeft" => 47,
        "ControlRight" => 48,
        "AltLeft" => 49,
        "AltRight" => 50,
        "SuperLeft" => 51,
        "SuperRight" => 52,
        "F1" => 53,
        "F2" => 54,
        "F3" => 55,
        "F4" => 56,
        "F5" => 57,
        "F6" => 58,
        "F7" => 59,
        "F8" => 60,
        "F9" => 61,
        "F10" => 62,
        "F11" => 63,
        "F12" => 64,
        "Minus" => 65,
        "Equal" => 66,
        "BracketLeft" => 67,
        "BracketRight" => 68,
        "Backslash" => 69,
        "Semicolon" => 70,
        "Quote" => 71,
        "Backquote" => 72,
        "Comma" => 73,
        "Period" => 74,
        "Slash" => 75,
        "Delete" => 76,
        "Home" => 77,
        "End" => 78,
        "PageUp" => 79,
        "PageDown" => 80,
        "CapsLock" => 81,
        _ => return None,
    };
    Some(idx)
}

/// Maps a Kratu `MouseButton::*` variant name to its bit index in `InputSnapshot::mouse_buttons`.
pub fn kratu_mouse_button_bit(name: &str) -> Option<u32> {
    match name {
        "Left" => Some(0),
        "Right" => Some(1),
        "Middle" => Some(2),
        "Back" => Some(3),
        "Forward" => Some(4),
        _ => None,
    }
}

/// Maps a Kratu `GamepadButton::*` variant name to its bit index in `InputSnapshot::gamepad_buttons`.
pub fn kratu_gamepad_button_bit(name: &str) -> Option<u32> {
    match name {
        "South" => Some(0),
        "East" => Some(1),
        "West" => Some(2),
        "North" => Some(3),
        "LeftTrigger" | "L1" => Some(4),
        "RightTrigger" | "R1" => Some(5),
        "DPadUp" => Some(6),
        "DPadDown" => Some(7),
        "DPadLeft" => Some(8),
        "DPadRight" => Some(9),
        "Start" => Some(10),
        "Select" => Some(11),
        _ => None,
    }
}

/// Pipe-delimited Bevy `KeyCode::*` names ordered strictly by `kratu_key_bit` index (`0..=81`).
const BEVY_KEY_CODES: &str = "KeyCode::KeyA|KeyCode::KeyB|KeyCode::KeyC|KeyCode::KeyD|KeyCode::KeyE|KeyCode::KeyF|KeyCode::KeyG|KeyCode::KeyH|KeyCode::KeyI|KeyCode::KeyJ|KeyCode::KeyK|KeyCode::KeyL|KeyCode::KeyM|KeyCode::KeyN|KeyCode::KeyO|KeyCode::KeyP|KeyCode::KeyQ|KeyCode::KeyR|KeyCode::KeyS|KeyCode::KeyT|KeyCode::KeyU|KeyCode::KeyV|KeyCode::KeyW|KeyCode::KeyX|KeyCode::KeyY|KeyCode::KeyZ|KeyCode::Digit0|KeyCode::Digit1|KeyCode::Digit2|KeyCode::Digit3|KeyCode::Digit4|KeyCode::Digit5|KeyCode::Digit6|KeyCode::Digit7|KeyCode::Digit8|KeyCode::Digit9|KeyCode::ArrowUp|KeyCode::ArrowDown|KeyCode::ArrowLeft|KeyCode::ArrowRight|KeyCode::Space|KeyCode::Enter|KeyCode::Escape|KeyCode::Backspace|KeyCode::Tab|KeyCode::ShiftLeft|KeyCode::ShiftRight|KeyCode::ControlLeft|KeyCode::ControlRight|KeyCode::AltLeft|KeyCode::AltRight|KeyCode::SuperLeft|KeyCode::SuperRight|KeyCode::F1|KeyCode::F2|KeyCode::F3|KeyCode::F4|KeyCode::F5|KeyCode::F6|KeyCode::F7|KeyCode::F8|KeyCode::F9|KeyCode::F10|KeyCode::F11|KeyCode::F12|KeyCode::Minus|KeyCode::Equal|KeyCode::BracketLeft|KeyCode::BracketRight|KeyCode::Backslash|KeyCode::Semicolon|KeyCode::Quote|KeyCode::Backquote|KeyCode::Comma|KeyCode::Period|KeyCode::Slash|KeyCode::Delete|KeyCode::Home|KeyCode::End|KeyCode::PageUp|KeyCode::PageDown|KeyCode::CapsLock";
/// Pipe-delimited Bevy `MouseButton::*` names ordered strictly by `kratu_mouse_button_bit` (`0..=4`).
const BEVY_MOUSE_BUTTONS: &str = "MouseButton::Left|MouseButton::Right|MouseButton::Middle|MouseButton::Back|MouseButton::Forward";
/// Inverse lookup from `InputSnapshot` key bit (`0..=81`) to Bevy `KeyCode::*` path.
pub fn kratu_key_bit_to_bevy(bit: u32) -> Option<&'static str> {
    BEVY_KEY_CODES.split('|').nth(bit as usize)
}
/// Inverse lookup from `InputSnapshot` mouse-button bit (`0..=4`) to Bevy `MouseButton::*` path.
pub fn kratu_mouse_button_bit_to_bevy(bit: u32) -> Option<&'static str> {
    BEVY_MOUSE_BUTTONS.split('|').nth(bit as usize)
}

/// Category of a host-exposed ECS item or leaf symbol inside [`HostSchema`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HostItemKind {
    /// Dense or sparse ECS component.
    #[default]
    Component,
    /// Plain POD value struct (`#[repr(C)]`, not an ECS component).
    Struct,
    /// Singleton POD resource.
    Resource,
    /// Non-POD opaque host resource borrowed via Slot 4 `res_ptr`.
    OpaqueResource,
    /// Global observer event.
    Event,
    /// Entity-targeted observer event.
    EntityEvent,
    /// Double-buffered message type.
    Message,
    /// Host Bevy `SystemSet`.
    Set,
    /// Direct-linked C ABI leaf function.
    ExternFn,
}

/// Calling convention mode for `extern fn` parameters.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExternParamMode {
    /// Pass POD value by value (or stack pointer for >16 B aggregates).
    #[default]
    Value,
    /// Pass shared reference `&T` / `&OpaqueResource`.
    Ref,
    /// Pass mutable reference `&mut T` / `&mut OpaqueResource`.
    RefMut,
}

/// Catalog entry for a host symbol belonging to an unenabled Cargo feature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisabledFeatureSymbol {
    /// Canonical Kratu symbol path (e.g. `"SpriteParams"`, `"avian::raycast"`).
    pub canonical_name: String,
    /// Item kind.
    pub kind: HostItemKind,
    /// Cargo feature required to enable it (e.g. `"kalpa/bevy_sprite"`, `"kalpa/avian3d"`).
    pub required_feature: String,
}

/// Host-provided schema registry passed to [`crate::analyze`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSchema {
    /// Host components (`Transform`, `GlobalTransform`, `SurfaceParams`, `DespawnOnExit`, `ChildOf`, etc.).
    #[serde(default)]
    pub components: Vec<HostTypeSchema>,
    /// Host POD value structs (`UiVal`, `UiRectVal`, `PodOptionVec2`, etc.).
    #[serde(default)]
    pub structs: Vec<HostTypeSchema>,
    /// Host resources (`FrameTime`, `InputSnapshot`, `TransformLayout`, `SpatialWorld`, etc.).
    #[serde(default)]
    pub resources: Vec<HostTypeSchema>,
    /// Host events (`extern event` / `extern entity event`).
    #[serde(default)]
    pub events: Vec<HostTypeSchema>,
    /// Host messages (`AppExit`, `PlaySound`, etc.).
    #[serde(default)]
    pub messages: Vec<HostTypeSchema>,
    /// Host pure leaf functions (`math::quat_from_euler`, `avian::raycast`, etc.).
    #[serde(default)]
    pub extern_fns: Vec<HostFnSig>,
    /// Host external system paths (`host::sync_bounds`, etc.).
    #[serde(default)]
    pub extern_systems: Vec<String>,
    /// Host external `SystemSet` paths (`host::PhysicsSet`, `avian::PhysicsSystems`, etc.).
    #[serde(default)]
    pub extern_sets: Vec<String>,
    /// Catalog of known feature-gated symbols that are disabled in the current build.
    #[serde(default)]
    pub disabled_catalog: Vec<DisabledFeatureSymbol>,
}

/// Schema descriptor for a host-provided POD component, resource, opaque resource, event, or message.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostTypeSchema {
    /// Canonical type name as referenced in Kratu source (e.g. `"Transform"`, `"SpriteParams"`).
    #[serde(alias = "canonical_name")]
    pub name: String,
    /// Host item category.
    #[serde(default)]
    pub kind: HostItemKind,
    /// 64-bit FNV-1a schema hash (`0` skips hash check during `resolve_handle`).
    #[serde(default)]
    pub schema_hash: u64,
    /// Total byte size (`0` for tags and opaque resources).
    #[serde(default)]
    pub size: u32,
    /// Byte alignment (`1` for tags and opaque resources).
    #[serde(default)]
    pub align: u32,
    /// True for read-only host types (`GlobalTransform`, `FrameTime`, `InputSnapshot`, `TransformLayout`, `ChildOf`).
    #[serde(default)]
    pub readonly: bool,
    /// True if stored as `@sparse` (`COL_FLAG_SPARSE` / `COMP_FLAG_SPARSE`).
    #[serde(default)]
    pub is_sparse: bool,
    /// POD fields in declaration/layout order.
    #[serde(default)]
    pub fields: Vec<HostFieldSchema>,
    /// Exact default byte image (`size` bytes) for partial struct literal initialization (empty for opaque resources).
    #[serde(default)]
    pub default_bytes: Vec<u8>,
    /// Canonical Rust import path for graduated transpilation (e.g. `"kalpa_sync::SurfaceParams"`).
    #[serde(default)]
    pub rust_import_path: String,
    /// Optional Bevy plugin path required in graduated `app.add_plugins(...)`.
    #[serde(default)]
    pub rust_plugin_path: Option<String>,
    /// Optional Cargo feature gate on `kalpa` (e.g. `"kalpa/bevy_sprite"`).
    #[serde(default)]
    pub required_feature: Option<String>,
}

impl HostTypeSchema {
    /// Returns the canonical Kratu type name.
    pub fn canonical_name(&self) -> &str {
        &self.name
    }

    /// Returns `true` when this entry describes an `extern opaque resource`.
    pub fn is_opaque(&self) -> bool {
        self.kind == HostItemKind::OpaqueResource
    }
}

/// Field descriptor inside a [`HostTypeSchema`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostFieldSchema {
    /// Field name.
    pub name: String,
    /// Kratu field type.
    pub ty: MirType,
    /// Byte offset (`offset_of!`).
    pub offset: u32,
    /// Field byte size.
    pub size: u32,
    /// Field byte alignment.
    pub align: u32,
    /// True if field-level mutation is forbidden.
    #[serde(default)]
    pub readonly: bool,
}

/// Canonical signature for a direct-linked C ABI pure leaf `extern fn`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostFnSig {
    /// Kratu path (e.g. `"math::quat_from_euler"`).
    pub path: String,
    /// Linker symbol name in `host_api_syms` (e.g. `"host_quat_from_euler"`).
    pub symbol: String,
    /// Canonical parameter types.
    pub params: Vec<MirType>,
    /// Parameter passing modes (`Value`, `Ref`, `RefMut`; empty defaults to all `Value`).
    #[serde(default)]
    pub param_modes: Vec<ExternParamMode>,
    /// Canonical return type (`MirType::Unit` for void).
    pub ret: MirType,
    /// Optional Rust helper path for graduated transpilation.
    #[serde(default)]
    pub rust_import_path: Option<String>,
    /// Optional Cargo feature gate on `kalpa`.
    #[serde(default)]
    pub required_feature: Option<String>,
}

/// Physical POD ABI layout for `Option<T>` inside Kratu JIT.
///
/// Unlike Rust's unspecified `Option<T>` representation, Kratu guarantees one of four
/// deterministic C-ABI layouts so JIT code and host memory agree on every byte:
/// - [`OptionLayout::EntityNiche`]: `8 B / 8 B`, `EntityBits(0) == None`.
/// - [`OptionLayout::BoolNiche`]: `1 B / 1 B`, `0 = Some(false)`, `1 = Some(true)`, `2 = None`.
/// - [`OptionLayout::EnumNiche`]: `1 B / 1 B`, `0..=254 = Some(variant)`, `255 = None`.
/// - [`OptionLayout::PodTag`]: `#[repr(C)] struct PodOption<T> { is_some: u8, _pad, value: T }`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OptionLayout {
    /// `Option<Entity>`: `8 B / 8 B`, `0_u64` (`EntityBits::INVALID`) == `None`.
    EntityNiche,
    /// `Option<bool>`: `1 B / 1 B`, `0 = Some(false)`, `1 = Some(true)`, `2 = None`.
    BoolNiche,
    /// `Option<Enum>`: `1 B / 1 B`, `255 = None` (`sema` rejects discriminant `255` with `E0105`).
    EnumNiche,
    /// `#[repr(C, u8)]` tagged-union enum (`0..=254` variants, `255 = None` at byte offset `0`).
    TaggedEnumNiche {
        /// Total enum size in bytes (matching `TaggedEnum::size`).
        size: u32,
        /// Total enum alignment in bytes.
        align: u32,
    },
    /// `#[repr(C)] PodOption<T> { is_some: u8, _pad, value: T }` for all other POD types.
    PodTag {
        /// Total `PodOption<T>` size in bytes (padded up to `align`).
        size: u32,
        /// Total `PodOption<T>` alignment in bytes (`align(T).max(1)`).
        align: u32,
        /// Byte offset of `value: T` (`align_up(1, align)`).
        value_offset: u32,
    },
}

/// Variant metadata for a `#[repr(C, u8)]` POD tagged-union enum ([`MirType::TaggedEnum`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirEnumVariant {
    /// Variant identifier.
    pub name: String,
    /// `u8` discriminant stored at byte offset `0`.
    pub discriminant: u8,
    /// Byte offset where this variant's payload fields begin (`0` if unit variant).
    pub payload_offset: u32,
    /// Solved POD fields of this variant (relative to the enum base or payload; stored with absolute byte offsets from enum base).
    pub fields: Vec<MirField>,
}

/// Kratu POD & local MIR type system (`KRATU_SPEC.md §3.2`).
///
/// Every variant except [`MirType::Unit`], [`MirType::Usize`], and [`MirType::OpaqueResource`]
/// is a fixed-size, zero-heap Plain-Old-Data (`POD`) type that can be stored directly inside
/// Bevy ECS archetype columns and described via a `40 B` `kalpa_abi::FieldDesc`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirType {
    /// Unit `()` (`0 B / 1 B`; expressions and void returns only).
    #[default]
    Unit,
    /// `bool` (`1 B / 1 B`, strictly `0` or `1` across the C ABI).
    Bool,
    /// Unsigned 8-bit integer (`1 B / 1 B`).
    U8,
    /// Signed 8-bit integer (`1 B / 1 B`).
    I8,
    /// Unsigned 16-bit integer (`2 B / 2 B`).
    U16,
    /// Signed 16-bit integer (`2 B / 2 B`).
    I16,
    /// Unsigned 32-bit integer (`4 B / 4 B`).
    U32,
    /// Signed 32-bit integer (`4 B / 4 B`; default for unsuffixed `IntLit`).
    I32,
    /// Unsigned 64-bit integer (`8 B / 8 B`).
    U64,
    /// Signed 64-bit integer (`8 B / 8 B`).
    I64,
    /// Pointer-sized unsigned count (`8 B / 8 B`; query sink locals only — banned in stored POD via `E0103`).
    Usize,
    /// 32-bit IEEE-754 float (`4 B / 4 B`; default for unsuffixed `FloatLit`).
    F32,
    /// 64-bit IEEE-754 float (`8 B / 8 B`).
    F64,
    /// `glam::Vec2` (`8 B / 4 B`, `[f32; 2]`).
    Vec2,
    /// `glam::Vec3` (`12 B / 4 B`, `[f32; 3]` — NEVER load/store as a 16-byte SIMD lane!).
    Vec3,
    /// `glam::Vec4` (`16 B / 16 B`, `[f32; 4]`).
    Vec4,
    /// `glam::Quat` (`16 B / 16 B`, `[x, y, z, w]`).
    Quat,
    /// `glam::Mat4` (`64 B / 16 B`, 4 column vectors of `vec4`).
    Mat4,
    /// `kalpa_abi::EntityBits` (`8 B / 8 B`, exact Bevy `Entity::to_bits()`, `0` = invalid sentinel).
    Entity,
    /// `kalpa_abi::InlineStr<N>` (`(4 + N) B / 4 B`; `N % 4 == 0` enforced by `sema` `E0104`).
    InlineStr(u32),
    /// Fixed-size inline array `[T; N]` (`size(T) * N` bytes, `align(T)` alignment).
    Array(Box<MirType>, u32),
    /// Solved `#[repr(C)]` POD struct (with explicit `_kalpa_pad_N` zero-padding fields).
    Struct {
        /// Canonical struct name.
        name: String,
        /// Solved byte size (multiple of `align`).
        size: u32,
        /// Solved byte alignment (max of field alignments, at least `1`).
        align: u32,
        /// Solved fields in ascending offset order (including `_kalpa_pad_N` padding).
        fields: Vec<MirField>,
    },
    /// `#[repr(u8)]` POD unit-only enum (`1 B / 1 B`).
    Enum {
        /// Canonical enum name.
        name: String,
        /// `(variant_name, discriminant)` pairs in declaration order.
        variants: Vec<(String, u8)>,
    },
    /// `#[repr(C, u8)]` POD tagged-union enum with per-variant POD payloads.
    TaggedEnum {
        /// Canonical enum name.
        name: String,
        /// Solved byte size (multiple of `align`).
        size: u32,
        /// Solved byte alignment (`max(1, max_variant_align)`).
        align: u32,
        /// Variants in declaration order with `u8` discriminants and solved POD fields.
        variants: Vec<MirEnumVariant>,
    },
    /// Non-POD opaque host resource borrowed exclusively via `&R` / `&mut R` (`Slot 4 res_ptr`).
    OpaqueResource(String),
    /// POD `Option<T>` using one of the deterministic [`OptionLayout`] representations.
    Option(Box<MirType>),
    /// Local transient tuple `(T0, T1, ...)` (banned from stored POD fields via `E0103`).
    Tuple(Vec<MirType>),
}

impl MirType {
    /// Computes deterministic `#[repr(C)]` `(total_size, max_align, elem_offsets)` for a tuple.
    pub fn tuple_layout(elems: &[MirType]) -> (u32, u32, Vec<u32>) {
        if elems.is_empty() {
            return (0, 1, Vec::new());
        }
        let mut offset = 0u32;
        let mut max_align = 1u32;
        let mut offsets = Vec::with_capacity(elems.len());
        for elem in elems {
            let (sz, al) = elem.layout();
            let al = al.max(1);
            max_align = max_align.max(al);
            offset = align_up(offset, al);
            offsets.push(offset);
            offset = offset.saturating_add(sz);
        }
        (align_up(offset, max_align), max_align, offsets)
    }

    /// Returns `(size, align)` in bytes under Kratu's `#[repr(C)]` POD ABI.
    pub fn layout(&self) -> (u32, u32) {
        match self {
            Self::Unit => (0, 1),
            Self::Bool | Self::U8 | Self::I8 | Self::Enum { .. } => (1, 1),
            Self::U16 | Self::I16 => (2, 2),
            Self::U32 | Self::I32 | Self::F32 => (4, 4),
            Self::U64
            | Self::I64
            | Self::F64
            | Self::Entity
            | Self::Usize
            | Self::OpaqueResource(_) => (8, 8),
            Self::Vec2 => (8, 4),
            Self::Vec3 => (12, 4),
            Self::Vec4 | Self::Quat => (16, 16),
            Self::Mat4 => (64, 16),
            Self::InlineStr(n) => (4 + *n, 4),
            Self::Array(elem, len) => {
                let (es, ea) = elem.layout();
                (es.saturating_mul(*len), ea)
            }
            Self::Struct { size, align, .. } | Self::TaggedEnum { size, align, .. } => {
                (*size, *align)
            }
            Self::Option(inner) => match Self::option_niche_layout(inner) {
                OptionLayout::EntityNiche => (8, 8),
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => (1, 1),
                OptionLayout::TaggedEnumNiche { size, align }
                | OptionLayout::PodTag { size, align, .. } => (size, align),
            },
            Self::Tuple(elems) => {
                let (sz, al, _) = Self::tuple_layout(elems);
                (sz, al)
            }
        }
    }

    /// Byte size under Kratu's POD ABI.
    pub fn size(&self) -> u32 {
        self.layout().0
    }

    /// Byte alignment under Kratu's POD ABI.
    pub fn align(&self) -> u32 {
        self.layout().1
    }

    /// Returns the physical [`OptionLayout`] when `self` is `MirType::Option(_)`.
    pub fn option_layout(&self) -> Option<OptionLayout> {
        match self {
            Self::Option(inner) => Some(Self::option_niche_layout(inner)),
            _ => None,
        }
    }

    /// Returns the physical [`OptionLayout`] for `Option<inner>`.
    ///
    /// Invariant: `sema` MUST reject `Option<E>` with `E0105` if enum `E`
    /// has `> 255` variants or any variant with discriminant `255` (reserved for `None`).
    pub fn option_niche_layout(inner: &MirType) -> OptionLayout {
        match inner {
            Self::Entity => OptionLayout::EntityNiche,
            Self::Bool => OptionLayout::BoolNiche,
            Self::Enum { .. } => OptionLayout::EnumNiche,
            Self::TaggedEnum { size, align, .. } => OptionLayout::TaggedEnumNiche {
                size: *size,
                align: *align,
            },
            _ => {
                let (size, align, value_offset) = Self::pod_option_layout(inner);
                OptionLayout::PodTag {
                    size,
                    align,
                    value_offset,
                }
            }
        }
    }

    /// Computes `(size, align, value_offset)` for `#[repr(C)] PodOption<inner> { is_some: u8, _pad, value: inner }`.
    pub fn pod_option_layout(inner: &MirType) -> (u32, u32, u32) {
        let (v_size, v_align) = inner.layout();
        let align = v_align.max(1);
        let value_offset = align_up(1, align);
        let size = align_up(value_offset.saturating_add(v_size), align);
        (size, align, value_offset)
    }

    /// Maps this type to `kalpa_abi::FIELD_TYPE_*` (`0..=21`), or `None` for non-POD (`Unit`/`Usize`).
    pub fn abi_field_tag(&self) -> Option<u32> {
        Some(match self {
            Self::Bool => FIELD_TYPE_BOOL,
            Self::U8 => FIELD_TYPE_U8,
            Self::I8 => FIELD_TYPE_I8,
            Self::U16 => FIELD_TYPE_U16,
            Self::I16 => FIELD_TYPE_I16,
            Self::U32 => FIELD_TYPE_U32,
            Self::I32 => FIELD_TYPE_I32,
            Self::U64 => FIELD_TYPE_U64,
            Self::I64 => FIELD_TYPE_I64,
            Self::F32 => FIELD_TYPE_F32,
            Self::F64 => FIELD_TYPE_F64,
            Self::Vec2 => FIELD_TYPE_VEC2,
            Self::Vec3 => FIELD_TYPE_VEC3,
            Self::Vec4 => FIELD_TYPE_VEC4,
            Self::Quat => FIELD_TYPE_QUAT,
            Self::Mat4 => FIELD_TYPE_MAT4,
            Self::Entity => FIELD_TYPE_ENTITY,
            Self::InlineStr(_) => FIELD_TYPE_INLINE_STR,
            Self::Array(_, _) => FIELD_TYPE_ARRAY,
            Self::Struct { .. } => FIELD_TYPE_STRUCT,
            Self::Enum { .. } | Self::TaggedEnum { .. } => FIELD_TYPE_ENUM,
            Self::Option(_) => FIELD_TYPE_OPTION,
            Self::Unit | Self::Usize | Self::Tuple(_) | Self::OpaqueResource(_) => return None,
        })
    }

    /// Canonical recursive type string used for `FieldDesc::type_hash`.
    pub fn canonical_name(&self) -> String {
        match self {
            Self::Unit => "()".into(),
            Self::Bool => "bool".into(),
            Self::U8 => "u8".into(),
            Self::I8 => "i8".into(),
            Self::U16 => "u16".into(),
            Self::I16 => "i16".into(),
            Self::U32 => "u32".into(),
            Self::I32 => "i32".into(),
            Self::U64 => "u64".into(),
            Self::I64 => "i64".into(),
            Self::Usize => "usize".into(),
            Self::F32 => "f32".into(),
            Self::F64 => "f64".into(),
            Self::Vec2 => "vec2".into(),
            Self::Vec3 => "vec3".into(),
            Self::Vec4 => "vec4".into(),
            Self::Quat => "quat".into(),
            Self::Mat4 => "mat4".into(),
            Self::Entity => "Entity".into(),
            Self::InlineStr(n) => format!("InlineStr<{n}>"),
            Self::Array(elem, n) => format!("[{};{n}]", elem.canonical_name()),
            Self::Struct { name, .. }
            | Self::Enum { name, .. }
            | Self::TaggedEnum { name, .. }
            | Self::OpaqueResource(name) => name.clone(),
            Self::Option(inner) => format!("Option<{}>", inner.canonical_name()),
            Self::Tuple(elems) => {
                if elems.len() == 1 {
                    format!("({},)", elems[0].canonical_name())
                } else {
                    let parts: Vec<String> = elems.iter().map(Self::canonical_name).collect();
                    format!("({})", parts.join(", "))
                }
            }
        }
    }

    /// Canonical FNV-1a 64-bit `FieldDesc::type_hash`.
    pub fn type_hash(&self) -> u64 {
        fnv1a_64(self.canonical_name().as_bytes())
    }

    /// True for signed integer types.
    pub fn is_signed_int(&self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// True for unsigned integer types.
    pub fn is_unsigned_int(&self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::Usize
        )
    }

    /// True for integer types.
    pub fn is_int(&self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    /// True for floating-point types.
    pub fn is_float(&self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// Compilation profile controlling stripping of dev-only `.probe()` and `debug::gizmo_*`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BuildProfile {
    /// Live development JIT (`probe` and `DebugGizmo` retained).
    #[default]
    Dev,
    /// Release or Rust graduation (`probe` and `DebugGizmo` stripped).
    Release,
}

/// Table-driven Rust import & plugin requirement collected from [`HostSchema`] during lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirHostImport {
    /// Canonical Kratu symbol name (e.g. `"SurfaceParams"`, `"BodyCollider"`, `"SpatialWorld"`).
    pub canonical_name: String,
    /// Host item category.
    pub kind: HostItemKind,
    /// Canonical Rust import path (e.g. `"kalpa_sync::SurfaceParams"`).
    pub rust_import_path: String,
    /// Optional Bevy plugin path (e.g. `"kalpa_sync::KalpaSyncPlugin"`).
    pub rust_plugin_path: Option<String>,
    /// True for host sync components/resources whose writes should emit equality guards.
    pub is_sync_component: bool,
}

/// Complete lowered and optimized Kratu module IR.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MirModule {
    /// Canonical module name (`module a::b;`).
    pub name: String,
    /// Imported `.kratu` module paths (`use a::b;`).
    pub imports: Vec<String>,
    /// Table-driven Rust imports and plugins referenced from [`HostSchema`].
    pub host_imports: Vec<MirHostImport>,
    /// User-declared POD `struct` types.
    pub structs: Vec<MirType>,
    /// User-declared `enum` types (excluding `fsm` component enums).
    pub enums: Vec<MirType>,
    /// Canonical default byte images for standalone `enum` types (sorted by enum name).
    pub enum_defaults: Vec<(String, Vec<u8>)>,
    /// Local and extern components & tags (including desugared `fsm` enum components).
    pub components: Vec<MirComponent>,
    /// Local and extern singleton resources.
    pub resources: Vec<MirResource>,
    /// World `state` and `substate` declarations.
    pub states: Vec<MirState>,
    /// Declared relationship names (`relation Foo;`).
    ///
    /// User-declared Kratu `relation`s register via Slot 0 as
    /// `ComponentDesc { size: 8, align: 8, flags: COMP_FLAG_RELATION }`
    /// (8 B `EntityBits` target payload) and resolve via `RESOLVE_KIND_REL`.
    pub relations: Vec<String>,
    /// Declared global and entity events.
    pub events: Vec<MirEvent>,
    /// Local and extern message schemas.
    pub messages: Vec<MirComponent>,
    /// Pure non-recursive module-local helper functions (`fn`).
    pub helper_fns: Vec<MirHelperFn>,
    /// Extern pure leaf functions referenced via `extern fn`.
    pub extern_fns: Vec<HostFnSig>,
    /// Schedule-independent systems (including desugared `fsm` transition systems).
    pub systems: Vec<MirSystem>,
    /// Decoupled schedule wiring entries (`Startup`, `Update`, `FixedUpdate`, `OnEnter`, `OnExit`, `once`).
    pub schedules: Vec<MirScheduleEntry>,
    /// Immediate observers (`on add<C>`, `on remove<C>`, `on Event`).
    pub observers: Vec<MirObserver>,
}

/// Solved POD field in a struct, component, resource, event, or message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirField {
    /// Field name (or `_kalpa_pad_N` for compiler padding).
    pub name: String,
    /// Field MIR type.
    pub ty: MirType,
    /// Byte offset.
    pub offset: u32,
    /// Byte size.
    pub size: u32,
    /// Byte alignment.
    pub align: u32,
    /// Canonical 64-bit FNV-1a type hash.
    pub type_hash: u64,
    /// `kalpa_abi::FIELD_TYPE_*` tag (`0..=21`).
    pub type_tag: u32,
    /// True if compiler-inserted `_kalpa_pad_N` zero padding.
    pub is_padding: bool,
}

/// Component, tag, or message declaration in MIR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirComponent {
    /// Component or message name.
    pub name: String,
    /// True if imported via `extern component` / `extern message`.
    pub is_extern: bool,
    /// Total byte size (`0` for tags).
    pub size: u32,
    /// Byte alignment (`1` for tags).
    pub align: u32,
    /// `kalpa_abi::COMP_FLAG_*` flags.
    pub flags: u32,
    /// 64-bit FNV-1a `schema_hash` (`0` for unpinned extern types).
    pub schema_hash: u64,
    /// Solved POD fields.
    pub fields: Vec<MirField>,
    /// Default byte image (`size` bytes, or empty if ZST/all-zero).
    pub default_bytes: Vec<u8>,
    /// Required component names (`require(...)`).
    pub required_comps: Vec<String>,
    /// Variant `(name, discriminant)` pairs for unit `fsm` enum components.
    pub enum_variants: Option<Vec<(String, u8)>>,
    /// Full variant payload metadata for `#[repr(C, u8)]` tagged-union `fsm` components.
    pub tagged_variants: Option<Vec<MirEnumVariant>>,
    /// True if annotated with `@immutable` (forbids `&mut` queries; transpiles `#[component(immutable)]`).
    pub immutable: bool,
}

/// Singleton POD or opaque resource declaration in MIR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirResource {
    /// Resource name.
    pub name: String,
    /// True if imported via `extern resource` / `extern opaque resource`.
    pub is_extern: bool,
    /// True if `extern opaque resource` (`COMP_FLAG_OPAQUE_RES`).
    pub is_opaque: bool,
    /// True if immutable (`FrameTime`, `InputSnapshot`, `TransformLayout`).
    pub readonly: bool,
    /// Total byte size.
    pub size: u32,
    /// Byte alignment.
    pub align: u32,
    /// 64-bit FNV-1a `schema_hash`.
    pub schema_hash: u64,
    /// Solved POD fields.
    pub fields: Vec<MirField>,
    /// Default byte image (`size` bytes).
    pub default_bytes: Vec<u8>,
}

/// World `state` or `substate` declaration in MIR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirState {
    /// State name.
    pub name: String,
    /// Optional `(parent_state_name, parent_variant_index)` for `substate`.
    pub parent: Option<(String, u32)>,
    /// Variant names in declaration order.
    pub variants: Vec<String>,
    /// Default variant index (`@default` or `0`).
    pub default_variant: u32,
}

/// Global `event` or targeted `entity event` declaration in MIR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirEvent {
    /// Event name.
    pub name: String,
    /// True if imported via `extern`.
    pub is_extern: bool,
    /// True for `entity event`, false for global `event`.
    pub is_entity_event: bool,
    /// Total byte size (`0` for tag-like events).
    pub size: u32,
    /// Byte alignment (`1` for ZST).
    pub align: u32,
    /// 64-bit FNV-1a `schema_hash`.
    pub schema_hash: u64,
    /// Solved POD fields.
    pub fields: Vec<MirField>,
    /// Default byte image.
    pub default_bytes: Vec<u8>,
}

/// Pure non-recursive module-local helper function (`fn`).
#[derive(Clone, Debug, PartialEq)]
pub struct MirHelperFn {
    /// Function name.
    pub name: String,
    /// Parameter `(name, type)` list.
    pub params: Vec<(String, MirType)>,
    /// Return type (`MirType::Unit` for void).
    pub ret: MirType,
    /// Function body statements.
    pub body: Vec<MirStmt>,
}

/// Explicit singleton resource parameter declared on a `sys`, `on`, or `fsm` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirResParam {
    /// Local binding name (e.g. `"time"`).
    pub name: String,
    /// Resource name (e.g. `"FrameTime"`).
    pub res_name: String,
    /// True for `&mut Res`, false for `&Res`.
    pub mutable: bool,
    /// True if `extern resource` / `extern opaque resource`.
    pub is_extern: bool,
    /// True if `extern opaque resource` (passed by raw pointer to `extern fn`).
    pub is_opaque: bool,
    /// Resource byte size (`0` for opaque resources).
    pub size: u32,
    /// Resource byte alignment (`1` for opaque resources).
    pub align: u32,
    /// Resource fields for offset resolution.
    pub fields: Vec<MirField>,
}

/// Schedule-independent ECS system lowered into MIR.
#[derive(Clone, Debug, PartialEq)]
pub struct MirSystem {
    /// System name.
    pub name: String,
    /// True if safe for `FOR_EACH_PAR` / `@par`.
    pub is_par: bool,
    /// Optional `@fuel(N)` override for bounded loop iterations (`None` = default `65_536`).
    pub fuel_limit: Option<u32>,
    /// Explicit header resource parameters (indexed `0..res_count` for Slot 4 `res_ptr`).
    pub params: Vec<MirResParam>,
    /// Flat list of queries used in `body`, ordered by `MirQueryChain::query_idx`.
    ///
    /// Invariant: MIR Passes 1–4 MUST keep `MirSystem::queries[q.query_idx]`
    /// and any embedded `MirStmt::QueryChain` / `MirExpr::QueryExpr` in `body` synchronized.
    pub queries: Vec<MirQueryChain>,
    /// System body statements.
    pub body: Vec<MirStmt>,
}

/// One-shot execution phase (`OncePre` or `OncePost`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MirOncePhase {
    /// Permanent `OncePre` anchor (runs before `KalpaDynamicSet`).
    Pre,
    /// Permanent `OncePost` anchor (runs after `KalpaDynamicSet`; default for `once`).
    Post,
}

/// Composable boolean `when` run condition over `in_state(State::Variant)` predicates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirWhenCond {
    /// Leaf state predicate `in_state(State::Variant)`.
    InState {
        /// State name.
        state: String,
        /// Target variant index.
        variant: u32,
    },
    /// Logical negation `!cond`.
    Not(Box<MirWhenCond>),
    /// Short-circuit logical conjunction `lhs && rhs`.
    And(Box<MirWhenCond>, Box<MirWhenCond>),
    /// Short-circuit logical disjunction `lhs || rhs`.
    Or(Box<MirWhenCond>, Box<MirWhenCond>),
}

impl MirWhenCond {
    /// Converts this schedule run condition into a boolean [`MirExpr`] for JIT/Wasm entry guards.
    pub fn to_mir_expr(&self) -> MirExpr {
        match self {
            Self::InState { state, variant } => MirExpr::InState {
                state: state.clone(),
                variant: *variant,
            },
            Self::Not(inner) => MirExpr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(inner.to_mir_expr()),
                ty: MirType::Bool,
            },
            Self::And(lhs, rhs) => MirExpr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs.to_mir_expr()),
                rhs: Box::new(rhs.to_mir_expr()),
                ty: MirType::Bool,
            },
            Self::Or(lhs, rhs) => MirExpr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs.to_mir_expr()),
                rhs: Box::new(rhs.to_mir_expr()),
                ty: MirType::Bool,
            },
        }
    }

    /// Appends every distinct state name referenced by this condition in deterministic order.
    pub fn collect_in_states(&self, out: &mut Vec<String>) {
        match self {
            Self::InState { state, .. } => {
                if !out.contains(state) {
                    out.push(state.clone());
                }
            }
            Self::Not(inner) => inner.collect_in_states(out),
            Self::And(lhs, rhs) | Self::Or(lhs, rhs) => {
                lhs.collect_in_states(out);
                rhs.collect_in_states(out);
            }
        }
    }
}

/// Decoupled schedule entry wiring a system into a Bevy schedule or state transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirScheduleEntry {
    /// Target system name (local `sys`/`fsm` or `extern sys`).
    pub system: String,
    /// True if `system` refers to an `extern sys` rather than a local `MirSystem`.
    ///
    /// Invariant: `kratu-jit` skips emitting a `SystemDesc` for `is_extern_sys == true`
    /// entries and expresses ordering via `before_set` / `after_set` on adjacent local systems.
    pub is_extern_sys: bool,
    /// Schedule name (`"Startup"`, `"PreUpdate"`, `"Update"`, `"FixedUpdate"`, `"PostUpdate"`, `"Last"`, `"OnEnter"`, `"OnExit"`).
    pub schedule: String,
    /// Optional `set` or `chain` group name.
    pub set_name: Option<String>,
    /// Optional `before(Set)` ordering constraint.
    pub before_set: Option<String>,
    /// Optional `after(Set)` ordering constraint.
    pub after_set: Option<String>,
    /// Target `(state_name, variant_idx)` when `schedule` is `"OnEnter"` or `"OnExit"`.
    pub schedule_state: Option<(String, u32)>,
    /// Optional single positive `when in_state(State::Variant)` fast-path run condition.
    pub when_state: Option<(String, u32)>,
    /// Optional compound/negated `when` boolean run condition (mutually exclusive with `when_state`).
    pub when_cond: Option<MirWhenCond>,
    /// Optional `once` / `once(pre)` phase.
    pub once_phase: Option<MirOncePhase>,
}

/// Observer trigger category.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MirObserverKind {
    /// Global `on Event(ev)` observer.
    Global,
    /// Entity-targeted `on EntityEvent(ev, target: Entity)` observer.
    Entity,
    /// Lifecycle `on add<C>(e: Entity)` observer.
    OnAdd,
    /// Lifecycle `on remove<C>(e: Entity)` observer.
    OnRemove,
}

/// Immediate observer declaration in MIR.
#[derive(Clone, Debug, PartialEq)]
pub struct MirObserver {
    /// Unique observer symbol/name.
    pub name: String,
    /// True when declared as a reusable named template (`on handler(ev: EvType, ...) { ... }`)
    /// bound per-entity via `observe(handler)` (`OBS_FLAG_TEMPLATE`).
    pub is_template: bool,
    /// Observer trigger kind.
    pub kind: MirObserverKind,
    /// Event name (`Global`/`Entity`) or component name (`OnAdd`/`OnRemove`).
    pub target_name: String,
    /// True if `target_name` is an `extern` event or component.
    pub target_is_extern: bool,
    /// Optional local binding name for the event payload (`ev`).
    pub event_binding: Option<String>,
    /// Optional local binding name for the target entity (`target` / `raider`).
    pub target_binding: Option<String>,
    /// Event payload type (`MirType::Unit` for lifecycle/ZST).
    pub event_ty: MirType,
    /// Explicit header resource parameters.
    pub params: Vec<MirResParam>,
    /// Flat list of queries used in `body`, ordered by `MirQueryChain::query_idx`.
    ///
    /// Invariant: MIR Passes 1–4 MUST keep `MirObserver::queries[q.query_idx]`
    /// and any embedded `MirStmt::QueryChain` / `MirExpr::QueryExpr` in `body` synchronized.
    pub queries: Vec<MirQueryChain>,
    /// Optional `@fuel(N)` override for dynamic `for` loops (default `65_536`).
    pub fuel_limit: Option<u32>,
    /// Observer body statements.
    pub body: Vec<MirStmt>,
}

/// Structured MIR statement.
#[derive(Clone, Debug, PartialEq)]
pub enum MirStmt {
    /// Local variable binding (`let [mut] name: ty = expr;`).
    Let {
        /// Local variable name.
        name: String,
        /// Variable type.
        ty: MirType,
        /// Mutability flag.
        mutable: bool,
        /// Initializer expression.
        expr: MirExpr,
    },
    /// Assignment or compound assignment (`target op= expr;`).
    Assign {
        /// Destination l-value.
        target: MirLValue,
        /// Assignment operator.
        op: AssignOp,
        /// RHS expression.
        expr: MirExpr,
    },
    /// Standalone declarative `spawn { ... } children [...]` (`CmdOpcode::Spawn`).
    Spawn(MirSpawn),
    /// Bounded `spawn_batch(start..end, |var| ...)` (`CmdOpcode::SpawnBatch`).
    SpawnBatch {
        /// Loop induction variable name (`|i|`).
        var: String,
        /// Range start expression.
        start: MirExpr,
        /// Range end expression.
        end: MirExpr,
        /// True for `..=`, false for `..`.
        inclusive: bool,
        /// Spawned bundle template (may reference `var`).
        item: MirSpawn,
    },
    /// `insert(entity, { ... });` (`CmdOpcode::Insert` / `CmdOpcode::Observe`).
    Insert {
        /// Target entity expression.
        entity: MirExpr,
        /// Components to insert.
        comps: Vec<MirSpawnComp>,
        /// Module-local template observer indices attached per-entity (`observe(handler)`).
        observers: Vec<u32>,
    },
    /// `remove<A, B>(entity);` (`CmdOpcode::Remove`).
    Remove {
        /// Target entity expression.
        entity: MirExpr,
        /// Component names to remove.
        comps: Vec<String>,
    },
    /// `despawn(entity);` (`CmdOpcode::Despawn`).
    Despawn {
        /// Target entity expression.
        entity: MirExpr,
    },
    /// `set_state(State::Variant);` (`CmdOpcode::SetState`).
    SetState {
        /// Target state name.
        state: String,
        /// Target variant index.
        variant: u32,
    },
    /// `add_relation<Rel>(src, dst);` (`CmdOpcode::AddRelation`).
    AddRelation {
        /// Relation component name.
        rel: String,
        /// Source entity expression.
        src: MirExpr,
        /// Target entity expression.
        dst: MirExpr,
    },
    /// `remove_relation<Rel>(src, dst);` (`CmdOpcode::RemoveRelation`).
    RemoveRelation {
        /// Relation component name.
        rel: String,
        /// Source entity expression.
        src: MirExpr,
        /// Target entity expression.
        dst: MirExpr,
    },
    /// `trigger([target,] Event { ... });` (`CmdOpcode::Trigger`).
    Trigger {
        /// `Some(entity)` for `entity event`, `None` for global `event`.
        target: Option<MirExpr>,
        /// Event name.
        event: String,
        /// Event payload expression.
        payload: MirExpr,
    },
    /// `send(Message { ... });` (`CmdOpcode::SendMsg`).
    SendMsg {
        /// Message name.
        message: String,
        /// Message payload expression.
        payload: MirExpr,
    },
    /// `stop_propagation();` inside an `on ...` observer body (`OBS_CTX_STOP_PROPAGATE` / `ev.propagate(false)`).
    StopPropagation,
    /// Fluent `query(...)` or `messages<M>()` cascade executed via Slot 2 `for_each_chunk`.
    QueryChain(Box<MirQueryChain>),
    /// Structured log macro (`trace!`/`debug!`/`info!`/`warn!`/`error!`) via Slot 12.
    Log {
        /// `kalpa_abi::LOG_LEVEL_*` (`0..=4`).
        level: u8,
        /// Format template with `{}` placeholders.
        fmt: String,
        /// Format arguments.
        args: Vec<MirExpr>,
    },
    /// Non-crashing live assertion (`assert!(cond, "msg")`; logs `LOG_LEVEL_ERROR` on false).
    Assert {
        /// Boolean condition.
        cond: MirExpr,
        /// Failure message.
        msg: String,
    },
    /// Dev-only gizmo command (`0=Line`, `1=Sphere`, `2=Aabb`; stripped in Release/Transpile).
    DebugGizmo {
        /// Gizmo kind (`0=Line`, `1=Sphere`, `2=Aabb`).
        kind: u8,
        /// Gizmo arguments (`(p0, p1, color)`, `(center, radius, color)`, `(min, max, color)`).
        args: Vec<MirExpr>,
    },
    /// Conditional branch statement.
    If {
        /// Condition expression (`bool`).
        cond: MirExpr,
        /// True branch statements.
        then_body: Vec<MirStmt>,
        /// False branch statements.
        else_body: Vec<MirStmt>,
    },
    /// Exhaustive `match` statement.
    Match {
        /// Scrutinee expression.
        scrutinee: MirExpr,
        /// Scrutinee type.
        scrutinee_ty: MirType,
        /// Match arms `(pattern, body)`.
        arms: Vec<(MirPattern, Vec<MirStmt>)>,
    },
    /// Bounded `for var in start..[=]end` loop (fuel-guarded in JIT unless `static_trip_count` is `Some`).
    ForRange {
        /// Loop variable name.
        var: String,
        /// Range start expression.
        start: MirExpr,
        /// Range end expression.
        end: MirExpr,
        /// True for `..=`, false for `..`.
        inclusive: bool,
        /// Proven compile-time constant trip count (`Some(n)` elides runtime fuel checks in JIT).
        static_trip_count: Option<u32>,
        /// Loop body statements.
        body: Vec<MirStmt>,
    },
    /// `break;` inside bounded `ForRange`.
    Break,
    /// `continue;` inside bounded `ForRange`.
    Continue,
    /// `return [expr];` from `sys`/`on`/`fn`.
    Return(Option<MirExpr>),
    /// Pattern-destructuring `let <pat> = <expr> [else { <else_body> }];` statement.
    LetPat {
        /// Destructuring pattern.
        pat: MirPattern,
        /// Resolved scrutinee type.
        ty: MirType,
        /// Mutability flag for simple variable patterns.
        mutable: bool,
        /// Scrutinee expression.
        expr: MirExpr,
        /// Optional diverging `else` block (`let ... else { ... };`).
        else_body: Option<Vec<MirStmt>>,
    },
}

/// Target-side relationship traversal filter (`.related_from<Rel>(e)` / `.children_of(e)`).
#[derive(Clone, Debug, PartialEq)]
pub struct MirRelationTarget {
    /// Relation name (`"ChildOf"` for `.children_of(e)`, or user `relation Rel;` name).
    pub rel_name: String,
    /// True for built-in `ChildOf` (`.children_of(e)`).
    pub is_builtin_child_of: bool,
    /// Target entity expression whose incoming sources are iterated.
    pub target_expr: MirExpr,
}

/// Fused fluent `query(...)` or `messages<M>()` cascade.
///
/// Every chain executes via `KalpaHostApi` Slot 2 (`for_each_chunk`) in JIT mode, or lowers to
/// a native Bevy `Query` / `MessageReader` loop in standalone Rust transpilation:
/// - **`terms`** map 1-to-1 to `QueryDesc.terms` (minus `Entity`, which arrives in `ChunkView.entities`).
/// - **`entity_target`** switches the chain to single-entity O(1) Slot 5 (`entity_get`) dispatch,
///   reading with `is_mut = 0` for guards and fetching `is_mut = 1` lazily only on actual writes.
/// - **`filter`** gates both row body execution and selective `Changed<T>` tick stamping (Pass 2).
/// - **`parallel`** is set ONLY by Pass 1 when the chain is command- and message-free
///   (`.update` / `.count` / `.any`), selecting `FOR_EACH_PAR` vs. deterministic `FOR_EACH_SEQ`.
#[derive(Clone, Debug, PartialEq)]
pub struct MirQueryChain {
    /// Index into `MirSystem::queries` / `MirObserver::queries` (`SystemDesc.queries[query_idx]`).
    pub query_idx: u32,
    /// True for `messages<M>()` (`QUERY_KIND_MESSAGE`), false for ECS `query(...)` (`QUERY_KIND_ECS`).
    pub is_message: bool,
    /// Ordered query terms (including filter-only `with`/`without` and separate `changed`/`added` terms).
    pub terms: Vec<MirQueryTerm>,
    /// Optional `.named(expr)` entity name equality filter against `EntityName`.
    pub named_target: Option<MirExpr>,
    /// Optional `.entity(target)` single-entity fast-path (uses Slot 5 `entity_get` instead of Slot 2).
    pub entity_target: Option<MirExpr>,
    /// Optional `.related_from<Rel>(target)` / `.children_of(target)` source-refinement filter (`QUERY_KIND_RELATION_TARGET`).
    pub relation_target: Option<MirRelationTarget>,
    /// Optional `.filter(|c| expr)` predicate gating row execution and selective dirtying.
    pub filter: Option<MirExpr>,
    /// Optional `.probe("label")` dev telemetry label (stripped under [`BuildProfile::Release`]).
    pub probe_label: Option<String>,
    /// True when eligible for Slot 2 `FOR_EACH_PAR` across Bevy's `ComputeTaskPool`.
    pub parallel: bool,
    /// True when Pass 3 detected conflicting sequential queries that need Bevy `ParamSet` in Rust transpile.
    pub needs_param_set: bool,
    /// Terminal sink operation (exactly one per chain; `E0207` bans zero or multiple sinks).
    pub sink: MirSink,
    /// Optional local binding receiving the sink result (e.g. `let n = query(...).update(...)`).
    pub bind_result: Option<String>,
}

/// Access mode for a single [`MirQueryTerm`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MirQueryAccess {
    /// `Entity` handle column (`ChunkView.entities`).
    Entity,
    /// `&T` dense or sparse read.
    Read,
    /// `&mut T` dense or sparse write.
    Write,
    /// `?&T` optional read.
    OptRead,
    /// `?&mut T` optional write.
    OptWrite,
    /// `.with<T>()` presence filter.
    With,
    /// `.without<T>()` exclusion filter.
    Without,
    /// `.changed<T>()` change-tick filter.
    Changed,
    /// `.added<T>()` added-tick filter.
    Added,
}

/// Single term inside a [`MirQueryChain`].
///
/// Invariant: `.changed<T>()` and `.added<T>()` MUST be emitted as separate
/// filter terms (`MirQueryAccess::Changed` / `MirQueryAccess::Added`, without
/// `COL_FLAG_UNTRACKED`) so Bevy `summary_tick` pre-filtering works.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirQueryTerm {
    /// Closure cursor field name (e.g. `Some("tf")` for `tf: &mut Transform`), or `None` for filters.
    pub binding: Option<String>,
    /// Component or message name (or `"Entity"` when `access == Entity`).
    pub comp_name: String,
    /// True if host-provided `extern` component/message.
    pub is_extern: bool,
    /// True for user-declared Kratu `relation R;` resolved via `RESOLVE_KIND_REL`
    /// (registered as `ComponentDesc { size: 8, align: 8, flags: COMP_FLAG_RELATION }`);
    /// false for built-in `ChildOf` or regular components resolved via `RESOLVE_KIND_COMP`.
    pub is_relation: bool,
    /// Access/filter mode.
    pub access: MirQueryAccess,
    /// Term value type (`MirType::Entity` for `Entity`).
    pub ty: MirType,
    /// True if `@sparse` storage (`COL_FLAG_SPARSE`).
    pub sparse: bool,
    /// Index in `QueryDesc.terms` (`None` for `Entity`).
    pub term_idx: Option<u32>,
    /// Index in `ChunkView.cols` and bit index `0..=62` in dirty mask (`None` for `Entity` / `With` / `Without`).
    pub col_idx: Option<u32>,
    /// True when `.entity(target)` writes to this column lazily via Slot 5 `entity_get(..., is_mut = 1)`.
    pub lazy_mut: bool,
}

/// Terminal sink of a [`MirQueryChain`].
#[derive(Clone, Debug, PartialEq)]
pub enum MirSink {
    /// `.update(|c| { ... })` mutating matched rows (`selective_dirty_cols` lists written `col_idx` bits).
    Update {
        /// Body executed per matching row.
        body: Vec<MirStmt>,
        /// Column indices (`0..=62`) written on at least one path (stamped & returned in `dirty_mask`).
        selective_dirty_cols: Vec<u32>,
    },
    /// `.for_each(|c| { ... })` read-only sequential row iteration emitting commands/logs.
    ForEach {
        /// Body executed per matching row.
        body: Vec<MirStmt>,
    },
    /// `.spawn(|c| { ... })` coalesced batch spawn.
    SpawnBatch {
        /// Row closure parameter name.
        var: String,
        /// Spawned bundle template.
        item: MirSpawn,
    },
    /// `.despawn()` terminal sink despawning matched entities.
    Despawn,
    /// `.trigger(|c| ...)` terminal sink triggering an event per matched row.
    Trigger {
        /// Event name.
        event: String,
        /// Event payload expression.
        payload: MirExpr,
        /// Optional target entity expression (`entity event`).
        target: Option<MirExpr>,
    },
    /// `.send(|c| ...)` terminal sink sending a message per matched row.
    SendMsg {
        /// Message name.
        message: String,
        /// Message payload expression.
        payload: MirExpr,
    },
    /// `.reduce(init, |acc, c| expr)` fold over matched rows.
    Reduce {
        /// Initial accumulator expression.
        init: MirExpr,
        /// Accumulator binding name.
        acc_name: String,
        /// Step expression producing the next accumulator value.
        expr: MirExpr,
    },
    /// `.count()` returning `usize` count of matched rows.
    Count,
    /// `.any(|c| expr)` returning `bool` and setting `CHUNK_STOP` (`1 << 63`) on first match.
    Any {
        /// Predicate expression.
        expr: MirExpr,
    },
    /// `single(...)` returning `Option<T0>` (1 term) or `Option<(T0, T1, ...)>` (>=2 terms) iff count == 1.
    Single {
        /// Exact `Option<...>` return type.
        result_ty: MirType,
    },
}

impl MirSink {
    /// Returns the return [`MirType`] produced by this sink.
    pub fn result_type(&self) -> MirType {
        match self {
            Self::Update { .. }
            | Self::ForEach { .. }
            | Self::SpawnBatch { .. }
            | Self::Despawn
            | Self::Trigger { .. }
            | Self::SendMsg { .. }
            | Self::Count => MirType::Usize,
            Self::Reduce { init, .. } => init.ty(),
            Self::Any { .. } => MirType::Bool,
            Self::Single { result_ty } => result_ty.clone(),
        }
    }
}

/// Declarative entity spawn tree node (used by [`MirStmt::Spawn`], [`MirStmt::SpawnBatch`], and
/// [`MirSink::SpawnBatch`]).
///
/// # `TempSlot` Tree Indexing (Pass 4)
/// Because `CmdBuf` replays commands in one forward linear pass without heap pointers, nested
/// `children [ spawn { ... } ]` blocks link to their parent via 1-based `temp_slot` IDs:
/// - If `children` is empty, `temp_slot` is `None` (`0` on the wire).
/// - If `children` is non-empty, Pass 4 assigns a unique 1-based `temp_slot: Some(k)` (`1..=N`),
///   storing the newly spawned parent `Entity` at `temp_table[k - 1]` during replay so every
///   immediate child emits `CmdOpcode::Spawn` with `parent_kind = ENTITY_REF_TEMP` and
///   `parent_ref = k`.
#[derive(Clone, Debug, PartialEq)]
pub struct MirSpawn {
    /// Components inserted onto the spawned entity (copied from `default_bytes` + `field_writes`).
    pub comps: Vec<MirSpawnComp>,
    /// Module-local template observer indices attached to the spawned entity (`observe(handler)`).
    pub observers: Vec<u32>,
    /// Nested `children [ spawn ... ]` entities (`ChildOf` attached via this node's `temp_slot`).
    pub children: Vec<MirSpawn>,
    /// 1-based `TempSlot` index assigned by Pass 4 when `children` or `observers` is non-empty (`None` = `0` on wire).
    pub temp_slot: Option<u32>,
}

/// Single component initializer inside `spawn { ... }` or `insert(e, { ... })`.
///
/// # Why `default_bytes` Matters
/// Host components such as `Transform` (`scale = 1.0`, `rotation = Quat::IDENTITY`) and
/// `SurfaceParams` (`base_color = white`, `roughness = 0.5`) have **non-zero** defaults.
/// JIT always seeds the component payload from `default_bytes` (sourced from
/// [`HostTypeSchema::default_bytes`] or declared Kratu field defaults) before applying
/// `field_writes`, so partial literals like `Transform { translation: pos }` never produce
/// zero-scale or NaN-quaternion entities.
#[derive(Clone, Debug, PartialEq)]
pub struct MirSpawnComp {
    /// Canonical component name (e.g. `"Transform"`, `"Cube"`, `"DespawnOnExit"`).
    pub comp_name: String,
    /// True if host-provided `extern component`.
    pub is_extern: bool,
    /// Total byte size (`0` for tags).
    pub size: u32,
    /// Byte alignment (`1` for tags).
    pub align: u32,
    /// Default byte image copied before applying `field_writes` (never zero-filled for externs).
    pub default_bytes: Vec<u8>,
    /// Explicit field writes `(byte_offset, value_expr)` applied over `default_bytes`.
    pub field_writes: Vec<(u32, MirExpr)>,
}

/// Assignable destination l-value.
#[derive(Clone, Debug, PartialEq)]
pub enum MirLValue {
    /// Mutable local variable (`let mut x`).
    Local {
        /// Local variable name.
        name: String,
        /// Variable type.
        ty: MirType,
    },
    /// Mutable query column binding (`c.tf`, `c.m`, unwrapped `shield` from `c.sh`).
    ///
    /// `query_idx` indexes into `MirSystem::queries` / `MirObserver::queries` so
    /// outer and nested `.entity(...)` queries never collide on `term_idx`/`col_idx`.
    QueryCol {
        /// Index into `MirSystem::queries` / `MirObserver::queries`.
        query_idx: u32,
        /// Index in `QueryDesc.terms`.
        term_idx: u32,
        /// Index in `ChunkView.cols` / `dirty_mask`.
        col_idx: u32,
        /// True if optional column (`?&mut T`).
        is_opt: bool,
        /// True if `@sparse` column.
        sparse: bool,
        /// Column component type.
        ty: MirType,
    },
    /// Mutable resource header parameter (`&mut Res`, Slot 4 `res_ptr(res_idx, 1)`).
    Res {
        /// Index in `SystemDesc.resources` / `ObserverDesc.resources`.
        res_idx: u32,
        /// Resource type.
        ty: MirType,
    },
    /// Field projection at byte `offset` within `base`.
    Field {
        /// Base l-value.
        base: Box<MirLValue>,
        /// Byte offset of the field.
        offset: u32,
        /// Field type.
        ty: MirType,
    },
    /// Bounds-guarded array element projection `base[index]`.
    Index {
        /// Base array l-value.
        base: Box<MirLValue>,
        /// Element index expression.
        index: Box<MirExpr>,
        /// Stride of one array element in bytes.
        elem_size: u32,
        /// Compile-time array length `N`.
        len: u32,
        /// Element type.
        elem_ty: MirType,
    },
}

/// Self-typed MIR expression.
#[derive(Clone, Debug, PartialEq)]
pub enum MirExpr {
    /// Compile-time constant literal.
    Literal(MirConst),
    /// Local variable or loop/closure scalar binding.
    Local {
        /// Binding name.
        name: String,
        /// Binding type.
        ty: MirType,
    },
    /// Runtime `HandleId.0` (`u32`) of a declared `state` / `substate` (used for `DespawnOnExit`).
    StateHandle(String),
    /// Current query row `Entity` (`ChunkView.entities[row]` or `.entity(target)`).
    ///
    /// The `u32` payload is `query_idx`, indexing into `MirSystem::queries` /
    /// `MirObserver::queries` so outer and nested `.entity(...)` queries never collide.
    QueryEntity(u32),
    /// Reads a query column (`&T`, `&mut T`, `?&T` inside `Some`, or `messages<M>()` item).
    ///
    /// `query_idx` indexes into `MirSystem::queries` / `MirObserver::queries` so
    /// outer and nested `.entity(...)` queries never collide on `term_idx`/`col_idx`.
    QueryColRead {
        /// Index into `MirSystem::queries` / `MirObserver::queries`.
        query_idx: u32,
        /// Index in `QueryDesc.terms`.
        term_idx: u32,
        /// Index in `ChunkView.cols`.
        col_idx: u32,
        /// True if optional (`?&T`/`?&mut T`).
        is_opt: bool,
        /// True if `@sparse`.
        sparse: bool,
        /// Component or message type.
        ty: MirType,
    },
    /// Checks whether an optional query column (`?&T` / `?&mut T`) is present on the current row.
    ///
    /// `query_idx` indexes into `MirSystem::queries` / `MirObserver::queries` so
    /// outer and nested `.entity(...)` queries never collide on `term_idx`/`col_idx`.
    QueryOptIsSome {
        /// Index into `MirSystem::queries` / `MirObserver::queries`.
        query_idx: u32,
        /// Index in `QueryDesc.terms`.
        term_idx: u32,
        /// Index in `ChunkView.cols`.
        col_idx: u32,
        /// True if `@sparse`.
        sparse: bool,
    },
    /// Reads a singleton header resource (`Slot 4 res_ptr`).
    ResRead {
        /// Index in `SystemDesc.resources` / `ObserverDesc.resources`.
        res_idx: u32,
        /// Resource type.
        ty: MirType,
    },
    /// Reads the incoming event payload inside an `on Event(ev, ...)` observer.
    EventPayload(MirType),
    /// Reads the `target: Entity` parameter inside an observer.
    EventTarget,
    /// Evaluates `in_state(State::Variant)` (`bool`).
    InState {
        /// State name.
        state: String,
        /// Target variant index.
        variant: u32,
    },
    /// POD field read at byte `offset`.
    Field {
        /// Base expression.
        base: Box<MirExpr>,
        /// Byte offset.
        offset: u32,
        /// Field type.
        ty: MirType,
    },
    /// Bounds-guarded array indexing `base[index]`.
    Index {
        /// Base array expression.
        base: Box<MirExpr>,
        /// Index expression.
        index: Box<MirExpr>,
        /// Element byte size.
        elem_size: u32,
        /// Compile-time array length `N`.
        len: u32,
        /// Element type.
        elem_ty: MirType,
    },
    /// Vector lane swizzle (`.x`, `.xy`, `.rgb`, etc.).
    Swizzle {
        /// Base vector expression.
        base: Box<MirExpr>,
        /// Number of lanes in `base` (`2`, `3`, or `4`).
        src_lanes: u8,
        /// Selected lane indices (`0..4`).
        indices: Vec<u8>,
        /// Resulting scalar or vector type.
        ty: MirType,
    },
    /// Unary operation (`-`, `!`, `~`).
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<MirExpr>,
        /// Result type.
        ty: MirType,
    },
    /// Binary operation (`+`, `-`, `*`, `/`, `%`, comparisons, logical, bitwise).
    Binary {
        /// Operator.
        op: BinOp,
        /// Left-hand side.
        lhs: Box<MirExpr>,
        /// Right-hand side.
        rhs: Box<MirExpr>,
        /// Result type.
        ty: MirType,
    },
    /// Explicit `expr as to` conversion (saturating float-to-int in JIT).
    Cast {
        /// Source expression.
        expr: Box<MirExpr>,
        /// Source type.
        from: MirType,
        /// Target type.
        to: MirType,
    },
    /// Vector or quaternion constructor (`vec2`, `vec3`, `vec4`, `quat`).
    ConstructVec {
        /// Target vector type (`Vec2`, `Vec3`, `Vec4`, `Quat`).
        ty: MirType,
        /// Scalar `f32` lane expressions matching `ty` lane count (`2`, `3`, or `4`).
        elems: Vec<MirExpr>,
    },
    /// `mat4` constructor (16 `f32` column-major elements).
    ConstructMat {
        /// 16 scalar `f32` expressions.
        elems: Vec<MirExpr>,
    },
    /// Fixed array constructor (`[a, b, c]` or `[val; N]`).
    ConstructArray {
        /// Element type.
        elem_ty: MirType,
        /// Elements (or single element when `repeat == Some(n)`).
        elems: Vec<MirExpr>,
        /// `Some(n)` for repeat syntax `[val; N]`.
        repeat: Option<u32>,
    },
    /// Tuple literal constructor `(a, b, ...)`.
    ConstructTuple {
        /// Element expressions.
        elems: Vec<MirExpr>,
        /// Target `MirType::Tuple`.
        ty: MirType,
    },
    /// POD struct or component literal initialized from `default_bytes` + `field_writes`.
    ConstructStruct {
        /// Target `Struct` type.
        ty: MirType,
        /// Pre-filled default bytes.
        default_bytes: Vec<u8>,
        /// Explicit `(byte_offset, expr)` field writes.
        field_writes: Vec<(u32, MirExpr)>,
    },
    /// `Some(expr)` POD `Option<T>` construction.
    OptionSome {
        /// Wrapped value expression.
        expr: Box<MirExpr>,
        /// Inner type `T`.
        inner_ty: MirType,
    },
    /// `None` POD `Option<T>` construction.
    OptionNone {
        /// Inner type `T`.
        inner_ty: MirType,
    },
    /// POD `#[repr(C, u8)]` tagged-union variant constructor (`Enum::Variant { field: val }`).
    TaggedEnumLit {
        /// Target `MirType::TaggedEnum`.
        ty: MirType,
        /// Variant name.
        variant: String,
        /// `u8` discriminant stored at byte offset `0`.
        discriminant: u8,
        /// Pre-zeroed byte buffer length (`ty.size()`).
        size: u32,
        /// Full variant default bytes (discriminant at offset `0` + payload defaults at `payload_offset`).
        default_bytes: Vec<u8>,
        /// Explicit `(byte_offset, expr)` payload field writes.
        field_writes: Vec<(u32, MirExpr)>,
    },
    /// `FrameTime::wrapped_secs(period)` computed in `f64` before narrowing to `f32`.
    FrameTimeWrappedSecs {
        /// Index of `FrameTime` resource parameter (`res_idx`).
        res_idx: u32,
        /// Period expression (`f32`).
        period: Box<MirExpr>,
    },
    /// `Option<T>` method (`.is_some()`, `.is_none()`, `.unwrap_or(default)`).
    OptionMethod {
        /// Method kind.
        kind: OptionMethodKind,
        /// Receiver `Option<T>` expression.
        expr: Box<MirExpr>,
        /// Fallback expression for `UnwrapOr`.
        default: Option<Box<MirExpr>>,
        /// Inner type `T`.
        inner_ty: MirType,
    },
    /// `InlineStr<N>` method (`.len()`, `.is_empty()`).
    InlineStrMethod {
        /// Method kind.
        kind: InlineStrMethodKind,
        /// Receiver `InlineStr<N>` expression.
        expr: Box<MirExpr>,
        /// Fixed capacity `N`.
        cap: u32,
    },
    /// One of the 12 built-in pure math intrinsics.
    MathIntrinsic {
        /// Intrinsic kind.
        kind: IntrinsicKind,
        /// Argument expressions.
        args: Vec<MirExpr>,
        /// Return type.
        ty: MirType,
    },
    /// Direct-linked pure leaf `extern fn` call.
    ExternFnCall {
        /// Kratu path (e.g. `"math::quat_from_euler"`).
        path: String,
        /// Linker symbol name (e.g. `"host_quat_from_euler"`).
        symbol: String,
        /// Parameter types.
        params: Vec<MirType>,
        /// Parameter passing modes (`Value`, `Ref`, `RefMut`; empty defaults to all `Value`).
        param_modes: Vec<ExternParamMode>,
        /// Return type.
        ret: MirType,
        /// Call arguments.
        args: Vec<MirExpr>,
    },
    /// Module-local pure helper `fn` call.
    HelperFnCall {
        /// Helper function name.
        name: String,
        /// Call arguments.
        args: Vec<MirExpr>,
        /// Return type.
        ret: MirType,
    },
    /// `InputSnapshot` query method (`.is_pressed`, `.just_pressed`, `.mouse_pressed`).
    InputMethod {
        /// Index of `InputSnapshot` resource parameter (`res_idx`).
        res_idx: u32,
        /// Method kind.
        kind: InputMethodKind,
        /// Bit index (`kratu_key_bit` or `kratu_mouse_button_bit`).
        code: u32,
    },
    /// `GlobalTransform` read-only method (`.translation()`, `.forward()`, `.right()`, `.up()`).
    GlobalTransformMethod {
        /// Receiver `GlobalTransform` expression.
        expr: Box<MirExpr>,
        /// Method kind.
        kind: GlobalTransformMethodKind,
    },
    /// Conditional expression (`if cond { ... val } else { ... val }`).
    IfExpr {
        /// Boolean condition.
        cond: Box<MirExpr>,
        /// True branch statements.
        then_body: Vec<MirStmt>,
        /// True branch tail expression.
        then_val: Option<Box<MirExpr>>,
        /// False branch statements.
        else_body: Vec<MirStmt>,
        /// False branch tail expression.
        else_val: Option<Box<MirExpr>>,
        /// Result type.
        ty: MirType,
    },
    /// Exhaustive `match` expression.
    MatchExpr {
        /// Scrutinee expression.
        scrutinee: Box<MirExpr>,
        /// Scrutinee type.
        scrutinee_ty: MirType,
        /// Match arms `(pattern, stmts, tail_expr)`.
        arms: Vec<(MirPattern, Vec<MirStmt>, Option<Box<MirExpr>>)>,
        /// Result type.
        ty: MirType,
    },
    /// Value-returning fluent query or message chain (`.update`, `.for_each`, `.spawn`, `.despawn`, `.trigger`, `.send`, `.reduce`, `.count`, `.any`).
    QueryExpr(Box<MirQueryChain>),
}

impl MirExpr {
    /// Returns the resolved [`MirType`] of this expression.
    pub fn ty(&self) -> MirType {
        match self {
            Self::Literal(c) => c.ty(),
            Self::Local { ty, .. }
            | Self::QueryColRead { ty, .. }
            | Self::ResRead { ty, .. }
            | Self::EventPayload(ty)
            | Self::Field { ty, .. }
            | Self::Swizzle { ty, .. }
            | Self::Unary { ty, .. }
            | Self::Binary { ty, .. }
            | Self::Cast { to: ty, .. }
            | Self::ConstructVec { ty, .. }
            | Self::ConstructTuple { ty, .. }
            | Self::ConstructStruct { ty, .. }
            | Self::TaggedEnumLit { ty, .. }
            | Self::MathIntrinsic { ty, .. }
            | Self::IfExpr { ty, .. }
            | Self::MatchExpr { ty, .. } => ty.clone(),
            Self::FrameTimeWrappedSecs { .. } => MirType::F32,
            Self::StateHandle(_) => MirType::U32,
            Self::QueryEntity(_) | Self::EventTarget => MirType::Entity,
            Self::QueryOptIsSome { .. } | Self::InState { .. } => MirType::Bool,
            Self::InputMethod { kind, .. } => kind.return_type(),
            Self::Index { elem_ty, .. } => elem_ty.clone(),
            Self::ConstructMat { .. } => MirType::Mat4,
            Self::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => MirType::Array(
                Box::new(elem_ty.clone()),
                repeat.unwrap_or(elems.len() as u32),
            ),
            Self::OptionSome { inner_ty, .. } | Self::OptionNone { inner_ty } => {
                MirType::Option(Box::new(inner_ty.clone()))
            }
            Self::OptionMethod { kind, inner_ty, .. } => match kind {
                OptionMethodKind::IsSome | OptionMethodKind::IsNone => MirType::Bool,
                OptionMethodKind::UnwrapOr => inner_ty.clone(),
            },
            Self::InlineStrMethod { kind, .. } => match kind {
                InlineStrMethodKind::Len => MirType::U32,
                InlineStrMethodKind::IsEmpty => MirType::Bool,
            },
            Self::ExternFnCall { ret, .. } | Self::HelperFnCall { ret, .. } => ret.clone(),
            Self::GlobalTransformMethod { .. } => MirType::Vec3,
            Self::QueryExpr(q) => q.sink.result_type(),
        }
    }
}

/// Pattern in `match`, `if let`, and `let ... else` arms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirPattern {
    /// Wildcard `_`.
    Wildcard,
    /// Irrefutable local variable binding `x`.
    Binding(String),
    /// Tuple destructuring pattern `(p0, p1, ...)`.
    Tuple(Vec<MirPattern>),
    /// Integer literal pattern.
    Int(i64),
    /// Boolean literal pattern.
    Bool(bool),
    /// `#[repr(u8)]` enum variant discriminant.
    EnumVariant(u8),
    /// `#[repr(C, u8)]` tagged-union variant destructuring (`Enum::Variant { field: binding, ... }`).
    VariantStruct {
        /// Variant discriminant (`u8` at offset `0`).
        discriminant: u8,
        /// Bound fields: `(field_name, local_binding_name, byte_offset, field_ty)`.
        bindings: Vec<(String, String, u32, MirType)>,
    },
    /// `Option::None` pattern.
    None,
    /// `Option::Some(inner)` pattern with optional local binding name.
    Some {
        /// Optional local binding name (`Some(v)` -> `Some("v")`).
        binding: Option<String>,
        /// Nested inner pattern.
        inner: Box<MirPattern>,
    },
}

/// Compile-time constant value.
#[derive(Clone, Debug, PartialEq)]
pub enum MirConst {
    /// Unit `()`.
    Unit,
    /// `bool`.
    Bool(bool),
    /// `u8`.
    U8(u8),
    /// `i8`.
    I8(i8),
    /// `u16`.
    U16(u16),
    /// `i16`.
    I16(i16),
    /// `u32`.
    U32(u32),
    /// `i32`.
    I32(i32),
    /// `u64`.
    U64(u64),
    /// `i64`.
    I64(i64),
    /// `usize`.
    Usize(usize),
    /// `f32`.
    F32(f32),
    /// `f64`.
    F64(f64),
    /// `vec2`.
    Vec2([f32; 2]),
    /// `vec3`.
    Vec3([f32; 3]),
    /// `vec4`.
    Vec4([f32; 4]),
    /// `quat` (`[x, y, z, w]`).
    Quat([f32; 4]),
    /// `mat4` (column-major 16 floats).
    Mat4([f32; 16]),
    /// UTF-8 string literal (for `InlineStr<N>` or `StrView`).
    ///
    /// Invariant: `kratu-jit` MUST materialize string literals to the destination
    /// `InlineStr<N>` capacity (zero-padded to `N`), never reading past a shorter literal's stack slot.
    Str(String),
    /// Sentinel `Entity::PLACEHOLDER` (`0_u64` / `EntityBits(0)`) used for default array lanes.
    EntityPlaceholder,
    /// `#[repr(u8)]` enum variant discriminant.
    EnumVariant {
        /// Canonical enum name.
        enum_name: String,
        /// `u8` discriminant.
        discriminant: u8,
        /// Enum type definition.
        ty: MirType,
    },
}

impl MirConst {
    /// Returns the [`MirType`] of this constant.
    pub fn ty(&self) -> MirType {
        match self {
            Self::Unit => MirType::Unit,
            Self::Bool(_) => MirType::Bool,
            Self::U8(_) => MirType::U8,
            Self::I8(_) => MirType::I8,
            Self::U16(_) => MirType::U16,
            Self::I16(_) => MirType::I16,
            Self::U32(_) => MirType::U32,
            Self::I32(_) => MirType::I32,
            Self::U64(_) => MirType::U64,
            Self::I64(_) => MirType::I64,
            Self::Usize(_) => MirType::Usize,
            Self::F32(_) => MirType::F32,
            Self::F64(_) => MirType::F64,
            Self::Vec2(_) => MirType::Vec2,
            Self::Vec3(_) => MirType::Vec3,
            Self::Vec4(_) => MirType::Vec4,
            Self::Quat(_) => MirType::Quat,
            Self::Mat4(_) => MirType::Mat4,
            Self::Str(s) => {
                let n = align_up(s.len().max(4) as u32, 4);
                MirType::InlineStr(n)
            }
            Self::EntityPlaceholder => MirType::Entity,
            Self::EnumVariant { ty, .. } => ty.clone(),
        }
    }
}

/// Assignment operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AssignOp {
    /// `=`
    Assign,
    /// `+=`
    AddAssign,
    /// `-=`
    SubAssign,
    /// `*=`
    MulAssign,
    /// `/=`
    DivAssign,
    /// `%=`
    RemAssign,
    /// `&=`
    BitAndAssign,
    /// `|=`
    BitOrAssign,
    /// `^=`
    BitXorAssign,
    /// `<<=`
    ShlAssign,
    /// `>>=`
    ShrAssign,
}

/// Unary prefix operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation `-x`.
    Neg,
    /// Logical NOT `!x`.
    Not,
    /// Bitwise NOT `~x`.
    BitNot,
}

/// Binary operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/` (zero/overflow guarded in JIT)
    Div,
    /// `%` (zero/overflow guarded in JIT)
    Rem,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `&`
    BitAnd,
    /// `|`
    BitOr,
    /// `^`
    BitXor,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
}

/// Built-in pure math intrinsics (the 12 allowed intrinsics in `KRATU_SPEC.md §3.3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IntrinsicKind {
    /// `abs(x)`
    Abs,
    /// `min(a, b)`
    Min,
    /// `max(a, b)`
    Max,
    /// `clamp(x, lo, hi)`
    Clamp,
    /// `mix(a, b, t)`
    Mix,
    /// `sqrt(x)`
    Sqrt,
    /// `sin(x)`
    Sin,
    /// `cos(x)`
    Cos,
    /// `dot(a, b)`
    Dot,
    /// `cross(a, b)`
    Cross,
    /// `length(v)`
    Length,
    /// `normalize(v)`
    Normalize,
}

/// `Option<T>` method selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OptionMethodKind {
    /// `.is_some()`
    IsSome,
    /// `.is_none()`
    IsNone,
    /// `.unwrap_or(default)`
    UnwrapOr,
}

/// `InlineStr<N>` method selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InlineStrMethodKind {
    /// `.len() -> u32`
    Len,
    /// `.is_empty() -> bool`
    IsEmpty,
}

/// `InputSnapshot` method selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InputMethodKind {
    /// `.is_pressed(Key::*) -> bool`
    IsPressed,
    /// `.just_pressed(Key::*) -> bool`
    JustPressed,
    /// `.mouse_pressed(MouseButton::*) -> bool`
    MousePressed,
    /// `.gamepad_left_stick() -> vec2`
    GamepadLeftStick,
    /// `.gamepad_right_stick() -> vec2`
    GamepadRightStick,
    /// `.gamepad_left_trigger() -> f32`
    GamepadLeftTrigger,
    /// `.gamepad_right_trigger() -> f32`
    GamepadRightTrigger,
    /// `.gamepad_pressed(GamepadButton::*) -> bool`
    GamepadPressed,
    /// `.gamepad_just_pressed(GamepadButton::*) -> bool`
    GamepadJustPressed,
}

impl InputMethodKind {
    /// Returns the Kratu [`MirType`] returned by this input method.
    pub const fn return_type(self) -> MirType {
        match self {
            Self::IsPressed
            | Self::JustPressed
            | Self::MousePressed
            | Self::GamepadPressed
            | Self::GamepadJustPressed => MirType::Bool,
            Self::GamepadLeftStick | Self::GamepadRightStick => MirType::Vec2,
            Self::GamepadLeftTrigger | Self::GamepadRightTrigger => MirType::F32,
        }
    }
}

/// `GlobalTransform` method selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GlobalTransformMethodKind {
    /// `.translation() -> vec3`
    Translation,
    /// `.forward() -> vec3` (`-Z`)
    Forward,
    /// `.right() -> vec3` (`+X`)
    Right,
    /// `.up() -> vec3` (`+Y`)
    Up,
}

pub(crate) trait EnumVariantLookup {
    fn enum_variants<'a>(&'a self, ty: &'a MirType) -> Option<&'a [(String, u8)]>;
}

pub(crate) fn all_cov_with<'a>(
    sty: &MirType,
    mut pats: impl Iterator<Item = &'a MirPattern> + Clone,
    lookup: &dyn EnumVariantLookup,
) -> bool {
    if pats
        .clone()
        .any(|p| matches!(p, MirPattern::Wildcard | MirPattern::Binding(_)))
    {
        return true;
    }
    if *sty == MirType::Unit {
        return pats.any(|p| matches!(p, MirPattern::Tuple(ps) if ps.is_empty()));
    }
    if let MirType::Tuple(elem_tys) = sty {
        let rows: Vec<&[MirPattern]> = pats
            .filter_map(|p| match p {
                MirPattern::Tuple(ps) if ps.len() == elem_tys.len() => Some(ps.as_slice()),
                _ => None,
            })
            .collect();
        let row_refs: Vec<Vec<&MirPattern>> = rows.iter().map(|r| r.iter().collect()).collect();
        let slices: Vec<&[&MirPattern]> = row_refs.iter().map(Vec::as_slice).collect();
        return all_cov_tuple_with(elem_tys, &slices, lookup);
    }
    if let MirType::Option(inner) = sty {
        let has_none = pats.clone().any(|p| matches!(p, MirPattern::None));
        if !has_none {
            return false;
        }
        let has_catchall_some = pats.clone().any(|p| {
            matches!(
                p,
                MirPattern::Some {
                    binding: Some(_),
                    ..
                }
            ) || matches!(
                p,
                MirPattern::Some {
                    binding: None,
                    inner
                } if matches!(&**inner, MirPattern::Wildcard | MirPattern::Binding(_))
            )
        });
        if has_catchall_some {
            return true;
        }
        let some_inners: Vec<&MirPattern> = pats
            .filter_map(|p| match p {
                MirPattern::Some {
                    binding: None,
                    inner,
                } => Some(&**inner),
                _ => None,
            })
            .collect();
        return all_cov_with(inner, some_inners.into_iter(), lookup);
    }
    if *sty == MirType::Bool {
        return pats.clone().any(|p| matches!(p, MirPattern::Bool(true)))
            && pats.any(|p| matches!(p, MirPattern::Bool(false)));
    }
    lookup.enum_variants(sty).is_some_and(|variants| {
        !variants.is_empty()
            && variants.iter().all(|(_, d)| {
                pats.clone().any(|p| match p {
                    MirPattern::EnumVariant(x)
                    | MirPattern::VariantStruct {
                        discriminant: x, ..
                    } => x == d,
                    _ => false,
                })
            })
    })
}

pub(crate) fn reachable_match_arm_indices_with<'a>(
    scrutinee_ty: &MirType,
    pats: impl Iterator<Item = &'a MirPattern>,
    lookup: &dyn EnumVariantLookup,
) -> Vec<usize> {
    let mut kept_indices = Vec::new();
    let mut kept_pats: Vec<&MirPattern> = Vec::new();
    for (idx, pat) in pats.enumerate() {
        if !pat_subsumed_by_with(scrutinee_ty, pat, &kept_pats, lookup) {
            kept_indices.push(idx);
            kept_pats.push(pat);
        }
    }
    kept_indices
}

fn pat_subsumed_by_with(
    sty: &MirType,
    pat: &MirPattern,
    prev: &[&MirPattern],
    lookup: &dyn EnumVariantLookup,
) -> bool {
    static WILD: MirPattern = MirPattern::Wildcard;
    if prev.is_empty() {
        return false;
    }
    if prev
        .iter()
        .any(|p| matches!(p, MirPattern::Wildcard | MirPattern::Binding(_)))
    {
        return true;
    }
    match pat {
        MirPattern::Wildcard | MirPattern::Binding(_) => {
            all_cov_with(sty, prev.iter().copied(), lookup)
        }
        MirPattern::Int(v) => prev
            .iter()
            .any(|p| matches!(p, MirPattern::Int(x) if x == v)),
        MirPattern::Bool(b) => prev
            .iter()
            .any(|p| matches!(p, MirPattern::Bool(x) if x == b)),
        MirPattern::EnumVariant(d)
        | MirPattern::VariantStruct {
            discriminant: d, ..
        } => prev.iter().any(|p| match p {
            MirPattern::EnumVariant(x)
            | MirPattern::VariantStruct {
                discriminant: x, ..
            } => x == d,
            _ => false,
        }),
        MirPattern::None => prev.iter().any(|p| matches!(p, MirPattern::None)),
        MirPattern::Some { binding, inner } => {
            let inner_ty = match sty {
                MirType::Option(t) => t.as_ref(),
                _ => sty,
            };
            let some_prev: Vec<&MirPattern> = prev
                .iter()
                .filter_map(|p| match p {
                    MirPattern::Some {
                        binding: Some(_), ..
                    } => Some(&WILD),
                    MirPattern::Some {
                        binding: None,
                        inner: ip,
                    } => Some(ip.as_ref()),
                    _ => None,
                })
                .collect();
            let eff_inner = if binding.is_some() {
                &WILD
            } else {
                inner.as_ref()
            };
            pat_subsumed_by_with(inner_ty, eff_inner, &some_prev, lookup)
        }
        MirPattern::Tuple(ps) => match sty {
            MirType::Unit if ps.is_empty() => prev
                .iter()
                .any(|p| matches!(p, MirPattern::Tuple(qs) if qs.is_empty())),
            MirType::Tuple(elem_tys) if ps.len() == elem_tys.len() => {
                let target_row: Vec<&MirPattern> = ps.iter().collect();
                let prev_rows: Vec<Vec<&MirPattern>> = prev
                    .iter()
                    .filter_map(|p| match p {
                        MirPattern::Tuple(qs) if qs.len() == elem_tys.len() => {
                            Some(qs.iter().collect())
                        }
                        _ => None,
                    })
                    .collect();
                let prev_slices: Vec<&[&MirPattern]> =
                    prev_rows.iter().map(Vec::as_slice).collect();
                tuple_row_subsumed_by_with(elem_tys, &target_row, &prev_slices, lookup)
            }
            _ => false,
        },
    }
}

fn tuple_row_subsumed_by_with(
    elem_tys: &[MirType],
    target: &[&MirPattern],
    prev_rows: &[&[&MirPattern]],
    lookup: &dyn EnumVariantLookup,
) -> bool {
    static WILD: MirPattern = MirPattern::Wildcard;
    if prev_rows.is_empty() {
        return false;
    }
    if elem_tys.is_empty() {
        return true;
    }
    if prev_rows.iter().any(|r| {
        r.iter()
            .all(|p| matches!(p, MirPattern::Wildcard | MirPattern::Binding(_)))
    }) {
        return true;
    }
    match target[0] {
        MirPattern::Wildcard | MirPattern::Binding(_) => {
            let wild_rows: Vec<&[&MirPattern]> = prev_rows
                .iter()
                .filter(|r| matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_)))
                .map(|r| &r[1..])
                .collect();
            if !wild_rows.is_empty()
                && tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &wild_rows, lookup)
            {
                return true;
            }
            let col0: Vec<&MirPattern> = prev_rows.iter().map(|r| r[0]).collect();
            if !all_cov_with(&elem_tys[0], col0.into_iter(), lookup) {
                return false;
            }
            match &elem_tys[0] {
                MirType::Unit => {
                    let sub: Vec<&[&MirPattern]> = prev_rows
                        .iter()
                        .filter(|r| {
                            matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                                || matches!(r[0], MirPattern::Tuple(ps) if ps.is_empty())
                        })
                        .map(|r| &r[1..])
                        .collect();
                    tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
                }
                MirType::Bool => [true, false].iter().all(|&b| {
                    let sub: Vec<&[&MirPattern]> = prev_rows
                        .iter()
                        .filter(|r| {
                            matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                                || matches!(r[0], MirPattern::Bool(v) if *v == b)
                        })
                        .map(|r| &r[1..])
                        .collect();
                    tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
                }),
                MirType::Option(inner) => {
                    let none_sub: Vec<&[&MirPattern]> = prev_rows
                        .iter()
                        .filter(|r| {
                            matches!(
                                r[0],
                                MirPattern::Wildcard | MirPattern::Binding(_) | MirPattern::None
                            )
                        })
                        .map(|r| &r[1..])
                        .collect();
                    if !tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &none_sub, lookup)
                    {
                        return false;
                    }
                    let mut some_tys = Vec::with_capacity(elem_tys.len());
                    some_tys.push((**inner).clone());
                    some_tys.extend_from_slice(&elem_tys[1..]);
                    let mut some_target = Vec::with_capacity(target.len());
                    some_target.push(&WILD);
                    some_target.extend_from_slice(&target[1..]);
                    let some_rows: Vec<Vec<&MirPattern>> = prev_rows
                        .iter()
                        .filter_map(|r| match r[0] {
                            MirPattern::Wildcard
                            | MirPattern::Binding(_)
                            | MirPattern::Some {
                                binding: Some(_), ..
                            } => {
                                let mut v = Vec::with_capacity(r.len());
                                v.push(&WILD);
                                v.extend_from_slice(&r[1..]);
                                Some(v)
                            }
                            MirPattern::Some {
                                binding: None,
                                inner: ip,
                            } => {
                                let mut v = Vec::with_capacity(r.len());
                                v.push(ip.as_ref());
                                v.extend_from_slice(&r[1..]);
                                Some(v)
                            }
                            _ => None,
                        })
                        .collect();
                    let some_slices: Vec<&[&MirPattern]> =
                        some_rows.iter().map(Vec::as_slice).collect();
                    tuple_row_subsumed_by_with(&some_tys, &some_target, &some_slices, lookup)
                }
                MirType::Tuple(sub_tys) => {
                    let mut new_tys = Vec::with_capacity(sub_tys.len() + elem_tys.len() - 1);
                    new_tys.extend_from_slice(sub_tys);
                    new_tys.extend_from_slice(&elem_tys[1..]);
                    let mut new_target = vec![&WILD; sub_tys.len()];
                    new_target.extend_from_slice(&target[1..]);
                    let expanded: Vec<Vec<&MirPattern>> = prev_rows
                        .iter()
                        .filter_map(|r| match r[0] {
                            MirPattern::Wildcard | MirPattern::Binding(_) => {
                                let mut v = vec![&WILD; sub_tys.len()];
                                v.extend_from_slice(&r[1..]);
                                Some(v)
                            }
                            MirPattern::Tuple(ps) if ps.len() == sub_tys.len() => {
                                let mut v: Vec<&MirPattern> = ps.iter().collect();
                                v.extend_from_slice(&r[1..]);
                                Some(v)
                            }
                            _ => None,
                        })
                        .collect();
                    let exp_slices: Vec<&[&MirPattern]> =
                        expanded.iter().map(Vec::as_slice).collect();
                    tuple_row_subsumed_by_with(&new_tys, &new_target, &exp_slices, lookup)
                }
                _ => lookup.enum_variants(&elem_tys[0]).is_some_and(|variants| {
                    !variants.is_empty()
                        && variants.iter().all(|(_, d)| {
                            let sub: Vec<&[&MirPattern]> = prev_rows
                                .iter()
                                .filter(|r| {
                                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                                        || matches!(r[0], MirPattern::EnumVariant(x) | MirPattern::VariantStruct { discriminant: x, .. } if x == d)
                                })
                                .map(|r| &r[1..])
                                .collect();
                            tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
                        })
                }),
            }
        }
        MirPattern::Int(v) => {
            let sub: Vec<&[&MirPattern]> = prev_rows
                .iter()
                .filter(|r| {
                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                        || matches!(r[0], MirPattern::Int(x) if x == v)
                })
                .map(|r| &r[1..])
                .collect();
            tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
        }
        MirPattern::Bool(b) => {
            let sub: Vec<&[&MirPattern]> = prev_rows
                .iter()
                .filter(|r| {
                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                        || matches!(r[0], MirPattern::Bool(x) if x == b)
                })
                .map(|r| &r[1..])
                .collect();
            tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
        }
        MirPattern::EnumVariant(d)
        | MirPattern::VariantStruct {
            discriminant: d, ..
        } => {
            let sub: Vec<&[&MirPattern]> = prev_rows
                .iter()
                .filter(|r| {
                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                        || matches!(r[0], MirPattern::EnumVariant(x) | MirPattern::VariantStruct { discriminant: x, .. } if x == d)
                })
                .map(|r| &r[1..])
                .collect();
            tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
        }
        MirPattern::None => {
            let sub: Vec<&[&MirPattern]> = prev_rows
                .iter()
                .filter(|r| {
                    matches!(
                        r[0],
                        MirPattern::Wildcard | MirPattern::Binding(_) | MirPattern::None
                    )
                })
                .map(|r| &r[1..])
                .collect();
            tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
        }
        MirPattern::Some { binding, inner } => {
            let MirType::Option(inner_ty) = &elem_tys[0] else {
                return false;
            };
            let mut new_tys = Vec::with_capacity(elem_tys.len());
            new_tys.push((**inner_ty).clone());
            new_tys.extend_from_slice(&elem_tys[1..]);
            let mut new_target = Vec::with_capacity(target.len());
            new_target.push(if binding.is_some() {
                &WILD
            } else {
                inner.as_ref()
            });
            new_target.extend_from_slice(&target[1..]);
            let new_prev: Vec<Vec<&MirPattern>> = prev_rows
                .iter()
                .filter_map(|r| match r[0] {
                    MirPattern::Wildcard
                    | MirPattern::Binding(_)
                    | MirPattern::Some {
                        binding: Some(_), ..
                    } => {
                        let mut v = Vec::with_capacity(r.len());
                        v.push(&WILD);
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    MirPattern::Some {
                        binding: None,
                        inner: ip,
                    } => {
                        let mut v = Vec::with_capacity(r.len());
                        v.push(ip.as_ref());
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    _ => None,
                })
                .collect();
            let prev_slices: Vec<&[&MirPattern]> = new_prev.iter().map(Vec::as_slice).collect();
            tuple_row_subsumed_by_with(&new_tys, &new_target, &prev_slices, lookup)
        }
        MirPattern::Tuple(ps) => match &elem_tys[0] {
            MirType::Unit if ps.is_empty() => {
                let sub: Vec<&[&MirPattern]> = prev_rows
                    .iter()
                    .filter(|r| {
                        matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                            || matches!(r[0], MirPattern::Tuple(qs) if qs.is_empty())
                    })
                    .map(|r| &r[1..])
                    .collect();
                tuple_row_subsumed_by_with(&elem_tys[1..], &target[1..], &sub, lookup)
            }
            MirType::Tuple(sub_tys) if ps.len() == sub_tys.len() => {
                let mut new_tys = Vec::with_capacity(sub_tys.len() + elem_tys.len() - 1);
                new_tys.extend_from_slice(sub_tys);
                new_tys.extend_from_slice(&elem_tys[1..]);
                let mut new_target: Vec<&MirPattern> = ps.iter().collect();
                new_target.extend_from_slice(&target[1..]);
                let new_prev: Vec<Vec<&MirPattern>> = prev_rows
                    .iter()
                    .filter_map(|r| match r[0] {
                        MirPattern::Wildcard | MirPattern::Binding(_) => {
                            let mut v = vec![&WILD; sub_tys.len()];
                            v.extend_from_slice(&r[1..]);
                            Some(v)
                        }
                        MirPattern::Tuple(qs) if qs.len() == sub_tys.len() => {
                            let mut v: Vec<&MirPattern> = qs.iter().collect();
                            v.extend_from_slice(&r[1..]);
                            Some(v)
                        }
                        _ => None,
                    })
                    .collect();
                let prev_slices: Vec<&[&MirPattern]> = new_prev.iter().map(Vec::as_slice).collect();
                tuple_row_subsumed_by_with(&new_tys, &new_target, &prev_slices, lookup)
            }
            _ => false,
        },
    }
}

fn all_cov_tuple_with(
    elem_tys: &[MirType],
    rows: &[&[&MirPattern]],
    lookup: &dyn EnumVariantLookup,
) -> bool {
    static WILD: MirPattern = MirPattern::Wildcard;
    if rows.is_empty() {
        return false;
    }
    if elem_tys.is_empty() {
        return true;
    }
    if rows.iter().any(|r| {
        r.iter()
            .all(|p| matches!(p, MirPattern::Wildcard | MirPattern::Binding(_)))
    }) {
        return true;
    }
    let col0: Vec<&MirPattern> = rows.iter().map(|r| r[0]).collect();
    if !all_cov_with(&elem_tys[0], col0.into_iter(), lookup) {
        return false;
    }
    let wild_rows: Vec<&[&MirPattern]> = rows
        .iter()
        .filter(|r| matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_)))
        .map(|r| &r[1..])
        .collect();
    if !wild_rows.is_empty() && all_cov_tuple_with(&elem_tys[1..], &wild_rows, lookup) {
        return true;
    }
    match &elem_tys[0] {
        MirType::Unit => {
            let sub: Vec<&[&MirPattern]> = rows
                .iter()
                .filter(|r| {
                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                        || matches!(r[0], MirPattern::Tuple(ps) if ps.is_empty())
                })
                .map(|r| &r[1..])
                .collect();
            all_cov_tuple_with(&elem_tys[1..], &sub, lookup)
        }
        MirType::Bool => [true, false].iter().all(|&b| {
            let sub: Vec<&[&MirPattern]> = rows
                .iter()
                .filter(|r| {
                    matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                        || matches!(r[0], MirPattern::Bool(v) if *v == b)
                })
                .map(|r| &r[1..])
                .collect();
            all_cov_tuple_with(&elem_tys[1..], &sub, lookup)
        }),
        MirType::Option(inner) => {
            let none_sub: Vec<&[&MirPattern]> = rows
                .iter()
                .filter(|r| {
                    matches!(
                        r[0],
                        MirPattern::Wildcard | MirPattern::Binding(_) | MirPattern::None
                    )
                })
                .map(|r| &r[1..])
                .collect();
            if !all_cov_tuple_with(&elem_tys[1..], &none_sub, lookup) {
                return false;
            }
            let mut some_tys = Vec::with_capacity(elem_tys.len());
            some_tys.push((**inner).clone());
            some_tys.extend_from_slice(&elem_tys[1..]);
            let some_rows: Vec<Vec<&MirPattern>> = rows
                .iter()
                .filter_map(|r| match r[0] {
                    MirPattern::Wildcard | MirPattern::Binding(_) => {
                        let mut v = Vec::with_capacity(r.len());
                        v.push(&WILD);
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    MirPattern::Some {
                        binding: Some(_), ..
                    } => {
                        let mut v = Vec::with_capacity(r.len());
                        v.push(&WILD);
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    MirPattern::Some {
                        binding: None,
                        inner: ip,
                    } => {
                        let mut v = Vec::with_capacity(r.len());
                        v.push(ip.as_ref());
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    _ => None,
                })
                .collect();
            let some_slices: Vec<&[&MirPattern]> = some_rows.iter().map(Vec::as_slice).collect();
            all_cov_tuple_with(&some_tys, &some_slices, lookup)
        }
        MirType::Tuple(sub_tys) => {
            let mut new_tys = Vec::with_capacity(sub_tys.len() + elem_tys.len() - 1);
            new_tys.extend_from_slice(sub_tys);
            new_tys.extend_from_slice(&elem_tys[1..]);
            let expanded: Vec<Vec<&MirPattern>> = rows
                .iter()
                .filter_map(|r| match r[0] {
                    MirPattern::Wildcard | MirPattern::Binding(_) => {
                        let mut v = vec![&WILD; sub_tys.len()];
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    MirPattern::Tuple(ps) if ps.len() == sub_tys.len() => {
                        let mut v: Vec<&MirPattern> = ps.iter().collect();
                        v.extend_from_slice(&r[1..]);
                        Some(v)
                    }
                    _ => None,
                })
                .collect();
            let exp_slices: Vec<&[&MirPattern]> = expanded.iter().map(Vec::as_slice).collect();
            all_cov_tuple_with(&new_tys, &exp_slices, lookup)
        }
        _ => lookup.enum_variants(&elem_tys[0]).is_some_and(|variants| {
            !variants.is_empty()
                && variants.iter().all(|(_, d)| {
                    let sub: Vec<&[&MirPattern]> = rows
                        .iter()
                        .filter(|r| {
                            matches!(r[0], MirPattern::Wildcard | MirPattern::Binding(_))
                                || matches!(r[0], MirPattern::EnumVariant(x) | MirPattern::VariantStruct { discriminant: x, .. } if x == d)
                        })
                        .map(|r| &r[1..])
                        .collect();
                    all_cov_tuple_with(&elem_tys[1..], &sub, lookup)
                })
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mir_type_pod_layouts_match_spec() {
        assert_eq!(MirType::Bool.layout(), (1, 1));
        assert_eq!(MirType::Vec2.layout(), (8, 4));
        assert_eq!(MirType::Vec3.layout(), (12, 4));
        assert_eq!(MirType::Vec4.layout(), (16, 16));
        assert_eq!(MirType::Quat.layout(), (16, 16));
        assert_eq!(MirType::Mat4.layout(), (64, 16));
        assert_eq!(MirType::Entity.layout(), (8, 8));
        assert_eq!(MirType::InlineStr(64).layout(), (68, 4));
        assert_eq!(
            MirType::Array(Box::new(MirType::Vec4), 8).layout(),
            (128, 16)
        );
    }

    #[test]
    fn option_niche_and_pod_option_layouts_match_spec() {
        let opt_ent = MirType::Option(Box::new(MirType::Entity));
        assert_eq!(opt_ent.layout(), (8, 8));
        assert_eq!(opt_ent.option_layout(), Some(OptionLayout::EntityNiche));

        let opt_bool = MirType::Option(Box::new(MirType::Bool));
        assert_eq!(opt_bool.layout(), (1, 1));
        assert_eq!(opt_bool.option_layout(), Some(OptionLayout::BoolNiche));

        let team_enum = MirType::Enum {
            name: "Team".into(),
            variants: vec![("Red".into(), 0), ("Blue".into(), 1)],
        };
        let opt_enum = MirType::Option(Box::new(team_enum));
        assert_eq!(opt_enum.layout(), (1, 1));
        assert_eq!(opt_enum.option_layout(), Some(OptionLayout::EnumNiche));

        assert_eq!(MirType::pod_option_layout(&MirType::F32), (8, 4, 4));
        assert_eq!(MirType::pod_option_layout(&MirType::Vec3), (16, 4, 4));
        assert_eq!(MirType::pod_option_layout(&MirType::Vec4), (32, 16, 16));

        let opt_vec3 = MirType::Option(Box::new(MirType::Vec3));
        assert_eq!(opt_vec3.layout(), (16, 4));
        assert_eq!(
            opt_vec3.option_layout(),
            Some(OptionLayout::PodTag {
                size: 16,
                align: 4,
                value_offset: 4
            })
        );
    }

    #[test]
    fn abi_tags_and_type_hashes_are_consistent() {
        assert_eq!(MirType::Bool.abi_field_tag(), Some(FIELD_TYPE_BOOL));
        assert_eq!(MirType::Vec3.abi_field_tag(), Some(FIELD_TYPE_VEC3));
        assert_eq!(MirType::Entity.abi_field_tag(), Some(FIELD_TYPE_ENTITY));
        assert_eq!(
            MirType::Option(Box::new(MirType::Entity)).abi_field_tag(),
            Some(FIELD_TYPE_OPTION)
        );
        assert_eq!(MirType::Unit.abi_field_tag(), None);
        assert_eq!(MirType::Usize.abi_field_tag(), None);

        assert_ne!(MirType::U32.type_hash(), MirType::I32.type_hash());
        assert_eq!(
            MirType::Array(Box::new(MirType::Vec4), 8).canonical_name(),
            "[vec4;8]"
        );
    }

    #[test]
    fn mir_sink_result_types_match_spec() {
        let unit_expr = MirExpr::Literal(MirConst::Unit);
        let bool_expr = MirExpr::Literal(MirConst::Bool(true));
        let f32_expr = MirExpr::Literal(MirConst::F32(1.0));
        let empty_spawn = MirSpawn {
            comps: Vec::new(),
            observers: Vec::new(),
            children: Vec::new(),
            temp_slot: None,
        };

        assert_eq!(
            MirSink::Update {
                body: Vec::new(),
                selective_dirty_cols: Vec::new(),
            }
            .result_type(),
            MirType::Usize
        );
        assert_eq!(
            MirSink::ForEach { body: Vec::new() }.result_type(),
            MirType::Usize
        );
        assert_eq!(
            MirSink::SpawnBatch {
                var: "i".into(),
                item: empty_spawn,
            }
            .result_type(),
            MirType::Usize
        );
        assert_eq!(MirSink::Despawn.result_type(), MirType::Usize);
        assert_eq!(
            MirSink::Trigger {
                event: "Hit".into(),
                payload: unit_expr.clone(),
                target: None,
            }
            .result_type(),
            MirType::Usize
        );
        assert_eq!(
            MirSink::SendMsg {
                message: "ScoreDelta".into(),
                payload: unit_expr,
            }
            .result_type(),
            MirType::Usize
        );
        assert_eq!(
            MirSink::Reduce {
                init: f32_expr.clone(),
                acc_name: "acc".into(),
                expr: f32_expr,
            }
            .result_type(),
            MirType::F32
        );
        assert_eq!(MirSink::Count.result_type(), MirType::Usize);
        assert_eq!(
            MirSink::Any { expr: bool_expr }.result_type(),
            MirType::Bool
        );
    }

    #[test]
    fn kratu_key_bit_matches_runtime_boundaries() {
        assert_eq!(kratu_key_bit("A"), Some(0));
        assert_eq!(kratu_key_bit("Z"), Some(25));
        assert_eq!(kratu_key_bit("Digit0"), Some(26));
        assert_eq!(kratu_key_bit("Digit9"), Some(35));
        assert_eq!(kratu_key_bit("Up"), Some(36));
        assert_eq!(kratu_key_bit("ArrowUp"), Some(36));
        assert_eq!(kratu_key_bit("ShiftLeft"), Some(45));
        assert_eq!(kratu_key_bit("F1"), Some(53));
        assert_eq!(kratu_key_bit("F12"), Some(64));
        assert_eq!(kratu_key_bit("Comma"), Some(73));
        assert_eq!(kratu_key_bit("Period"), Some(74));
        assert_eq!(kratu_key_bit("Slash"), Some(75));
        assert_eq!(kratu_key_bit("CapsLock"), Some(81));
        assert_eq!(kratu_key_bit("UnknownKey"), None);
    }
}
