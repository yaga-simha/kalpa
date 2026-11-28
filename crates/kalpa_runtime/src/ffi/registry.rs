//! Host handle registry, padding-safe POD buffers, resource field migration, relation edges,
//! and double-buffered persistent message queues.
//!
//! # Intent
//!
//! Decouple guest modules (`.kratu` JIT scripts and native `.cdylib` libraries) from Bevy's
//! compile-time Rust `TypeId`s by assigning every built-in and guest-defined ECS item a dense,
//! 1-based [`HandleId`], while enabling zero-loss hot-reload migration for POD `resource` singletons.
//!
//! # How It Delivers
//!
//! - **Built-in types (`KalpaHostRegistry::init_builtins`):** Pre-registers Bevy's `Transform`,
//!   `GlobalTransform`, `ChildOf`, `kalpa_sync`'s render/camera/light POD components, `FrameTime`,
//!   `InputSnapshot`, `TransformLayout`, and `AppExit`.
//! - **Dynamic POD components & relations:** Registered into Bevy via
//!   `ComponentDescriptor::new_with_layout` with `drop = None` and `summary_tick = (storage == Table)`.
//!   Resizing an existing dense/sparse component returns `ERR_SCHEMA_MISMATCH` until a clean reset.
//! - **Hot-reload POD `resource` migration (`register_or_migrate_resource`):** Seeds a fresh buffer
//!   from the new `default_bytes`, copies matching `(name, type_hash, size)` fields via
//!   [`migrate_pod_fields`], and swaps the backing resource in place (or re-registers on size/align change).
//! - **Transitive `required_comps`:** Resolves `LOCAL_COMP_HANDLE_BIT` intra-module indices and
//!   rejects dependency cycles at registration time; `cmd_replay` expands the closure into a single
//!   `EntityWorldMut::insert_by_ids` archetype move.
//! - **Double-buffered `DynamicMessageQueues`:** Stores contiguous raw POD bytes across two frames
//!   (`buf_a` / `buf_b`), swapped in `Last`, with reader cursors persisted by
//!   `(mod_name, sys_name, msg_schema_hash)` across hot reloads.
//!
//! # Constraints & Order of Operations
//!
//! - **Padding-safe POD handling ([`PodBytes`] & [`AlignedPodBuf`]):** Rust structs may contain
//!   uninitialized padding bytes, and forming `&[u8]` over uninitialized bytes is UB. Raw POD
//!   snapshots therefore travel as `Vec<MaybeUninit<u8>>` and enter Bevy via aligned `OwningPtr`s.
//! - **No `Component` resizing live:** Changing `size`, `align`, `schema_hash`, or `comp_flags`
//!   on an existing ECS `component` or `relation` is rejected during validation (`validate_components`).
//!
//! # Outcomes
//!
//! Guests resolve handles once during `kalpa_module_init` (Slot 1), hot-reloaded `resource`s keep
//! tuned field values across field reorders/additions, and message readers never miss or duplicate
//! messages across frames or hot reloads.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - `ComponentDescriptor::new_with_layout` requires proving `Send + Sync` and valid `Layout` for
//!   dynamic untyped Bevy components/resources.
//! - Reading/writing untyped Bevy resources and handing [`OwningPtr`] to `insert_by_ids` require
//!   raw pointer copies and aligned heap allocation.
//! - Decoding guest C-ABI raw slices (`slice_from_raw`, `str_from_view`, `PodBytes::from_raw_or_zeroed`)
//!   crosses the FFI boundary.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Field-wise POD resource migration preserves matching `(name, type_hash, size)` fields:
//! migrate_pod_fields(&old_fields, old_buf.as_slice(), &new_fields, migrated.as_mut_slice());
//! ```

use core::alloc::Layout;
use core::mem::{ManuallyDrop, MaybeUninit, align_of, offset_of, size_of};
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy::ecs::archetype::Archetype;
use bevy::ecs::component::{ComponentCloneBehavior, ComponentDescriptor, ComponentId, StorageType};
use bevy::ecs::resource::IsResource;
use bevy::prelude::{
    ChildOf, Component, Entity, GlobalTransform, Mat4, Quat, Resource, Transform, Vec3, World,
};
use bevy::ptr::OwningPtr;
use kalpa_abi::{
    COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE, COMP_FLAG_RELATION,
    COMP_FLAG_RESOURCE, COMP_FLAG_SPARSE, COMP_FLAG_STATE, ComponentDesc, ExportedEntryFn,
    HandleId, KalpaResult, LOCAL_COMP_HANDLE_BIT, RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT,
    RESOLVE_KIND_FN, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_RES, RESOLVE_KIND_STATE,
    StrView,
};

use crate::states::DynamicStates;
use crate::types::{
    DynamicStateInfo, EntityName, FrameTime, InputSnapshot, KalpaDespawnOnExit, KalpaFieldMeta,
    KalpaInspectorExt, KalpaTypeMeta, OnceSystemInfo, TransformLayoutRes,
};
use crate::{CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceParams};

/// Maximum alignment (`16 B`) guaranteed directly by 16-byte-aligned `CmdBuf` slabs.
pub(crate) const MAX_POD_STACK_ALIGN: usize = 16;

// ---------------------------------------------------------------------------
// Padding-Safe POD Byte Containers & Raw ABI Slice Decoders
// ---------------------------------------------------------------------------

/// Zero-cost view of initialized bytes as `&[MaybeUninit<u8>]`.
///
/// Every initialized `u8` is a valid `MaybeUninit<u8>`, and `MaybeUninit<u8>` is
/// `#[repr(transparent)]`, allowing `CmdBuf` slices and [`PodBytes`] buffers to share one
/// unified copy/insertion path with zero allocation.
#[inline]
pub(crate) fn bytes_as_uninit(bytes: &[u8]) -> &[MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` has identical size and alignment to `u8`, `bytes.as_ptr()` is
    // non-null and valid for `bytes.len()` initialized bytes for the same lifetime.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<MaybeUninit<u8>>(), bytes.len()) }
}

/// Owned raw-POD byte buffer that safely tolerates uninitialized struct padding bytes.
///
/// Always stores `MaybeUninit<u8>` rather than `u8` so copying live ECS components/resources or
/// Rust `#[repr(Rust)]` defaults (like Bevy `Transform`) never produces `&[u8]` over uninit bytes.
#[derive(Clone, Default)]
pub(crate) struct PodBytes(Vec<MaybeUninit<u8>>);

impl core::fmt::Debug for PodBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PodBytes")
            .field("len", &self.0.len())
            .finish()
    }
}

impl PodBytes {
    /// Returns an empty zero-length buffer.
    pub(crate) const fn empty() -> Self {
        Self(Vec::new())
    }

    /// Allocates `len` zero-initialized bytes.
    pub(crate) fn zeroed(len: usize) -> Self {
        Self(vec![MaybeUninit::new(0u8); len])
    }

    /// Captures the raw byte representation of a POD value `val` without reading uninit padding as `u8`.
    pub(crate) fn from_value<T>(val: T) -> Self {
        let val = ManuallyDrop::new(val);
        let size = size_of::<T>();
        let mut out = vec![MaybeUninit::<u8>::uninit(); size];
        if size > 0 {
            let src = ptr::from_ref(&*val).cast::<MaybeUninit<u8>>();
            // SAFETY: `val` occupies `size` readable bytes (padding is valid to copy into
            // `MaybeUninit<u8>`) and `out` is a freshly allocated non-overlapping buffer.
            unsafe { ptr::copy_nonoverlapping(src, out.as_mut_ptr(), size) };
        }
        Self(out)
    }

    /// Copies `len` raw bytes from `ptr`, falling back to `zeroed(len)` when `ptr` is null or `len == 0`.
    ///
    /// # Safety
    /// - When `len > 0` and `ptr` is non-null, `ptr` MUST be valid for reading `len` bytes.
    pub(crate) unsafe fn from_raw_or_zeroed(ptr: *const u8, len: usize) -> Self {
        if len == 0 || ptr.is_null() {
            return Self::zeroed(len);
        }
        let mut out = vec![MaybeUninit::<u8>::uninit(); len];
        // SAFETY: Caller guarantees `ptr` is valid for reading `len` bytes, and `out` is a
        // fresh non-overlapping buffer of `len` `MaybeUninit<u8>` elements.
        unsafe { ptr::copy_nonoverlapping(ptr.cast::<MaybeUninit<u8>>(), out.as_mut_ptr(), len) };
        Self(out)
    }

    /// Returns `true` if the buffer has zero length.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Borrows the raw `MaybeUninit<u8>` slice.
    pub(crate) fn as_slice(&self) -> &[MaybeUninit<u8>] {
        &self.0
    }

    /// Mutably borrows the raw `MaybeUninit<u8>` slice.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [MaybeUninit<u8>] {
        &mut self.0
    }
}

/// Properly aligned owned byte buffer for passing dynamic POD components into Bevy via [`OwningPtr`].
///
/// Bevy's `EntityWorldMut::insert_by_ids` requires each [`OwningPtr`] to satisfy the target
/// component's exact alignment (which may exceed `Vec<u8>`'s 1-byte alignment).
pub(crate) struct AlignedPodBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedPodBuf {
    /// Allocates an `align`-aligned buffer and copies `bytes` into it without touching padding as `u8`.
    pub(crate) fn from_pod(bytes: &[MaybeUninit<u8>], align: usize) -> Result<Self, KalpaResult> {
        let align = align.max(1);
        let size = bytes.len();
        let layout =
            Layout::from_size_align(size, align).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
        if size == 0 {
            let align_nz = NonZeroUsize::new(align).ok_or(KalpaResult::ERR_INVALID_ARG)?;
            return Ok(Self {
                ptr: NonNull::without_provenance(align_nz),
                layout,
            });
        }
        // SAFETY: `size > 0` and `align` is a non-zero power of two validated by `Layout`.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        };
        // SAFETY: `bytes` is readable for `size` `MaybeUninit<u8>` bytes and `ptr` is a freshly
        // allocated disjoint block of `size` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.as_ptr().cast::<MaybeUninit<u8>>(), size);
        }
        Ok(Self { ptr, layout })
    }

    /// Convenience wrapper for initialized `&[u8]` slices.
    pub(crate) fn from_slice(bytes: &[u8], align: usize) -> Result<Self, KalpaResult> {
        Self::from_pod(bytes_as_uninit(bytes), align)
    }

    /// Borrows this aligned POD allocation as a Bevy [`OwningPtr`].
    ///
    /// Because dynamic Kalpa components have `drop = None`, Bevy bitwise-moves the bytes into
    /// archetype storage without invoking a destructor on `self.ptr`, leaving `Drop` free to
    /// release the backing heap block afterward.
    pub(crate) fn owning_ptr(&mut self) -> OwningPtr<'_> {
        // SAFETY: `self.ptr` is non-null, aligned to `self.layout.align()`, and valid for
        // `self.layout.size()` bytes for the borrow lifetime `'self`.
        unsafe { OwningPtr::new(self.ptr) }
    }
}

impl Drop for AlignedPodBuf {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: `self.ptr` was allocated via `std::alloc::alloc(self.layout)` in `from_pod`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

/// Converts a C-ABI `(ptr, count)` pair into a shared Rust slice, normalizing `(NULL, 0)` to `&[]`.
///
/// # Safety
/// - When `count > 0`, `ptr` MUST be non-null, properly aligned for `T`, and valid for reading
///   `count` contiguous initialized elements of `T` for the lifetime `'a`.
pub(crate) unsafe fn slice_from_raw<'a, T>(
    ptr: *const T,
    count: usize,
) -> Result<&'a [T], KalpaResult> {
    if count == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(KalpaResult::ERR_NULL_PTR);
    }
    // SAFETY: `ptr` is verified non-null and caller guarantees `count` valid, aligned `T` elements.
    Ok(unsafe { core::slice::from_raw_parts(ptr, count) })
}

/// Converts a C-ABI [`StrView`] to `&str`, normalizing `(NULL, 0)` to `""` and validating UTF-8.
pub(crate) fn str_from_view<'a>(view: StrView) -> Result<&'a str, KalpaResult> {
    // SAFETY: Guest ABI contract guarantees `view.ptr` is readable for `view.len` bytes when `len > 0`.
    let bytes = unsafe { slice_from_raw(view.ptr, view.len)? };
    core::str::from_utf8(bytes).map_err(|_| KalpaResult::ERR_INVALID_ARG)
}

// ---------------------------------------------------------------------------
// Handle Classification & Registry Entries
// ---------------------------------------------------------------------------

/// Classification of a registered handle in [`KalpaHostRegistry`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HandleKind {
    Component,
    Resource,
    Event,
    Message,
    Relation,
    State,
    ExportedFn,
}

impl HandleKind {
    /// Maps an ABI `RESOLVE_KIND_*` constant (Slot 1) to its typed [`HandleKind`].
    pub(crate) fn from_resolve_kind(kind: u32) -> Option<Self> {
        match kind {
            RESOLVE_KIND_COMP => Some(Self::Component),
            RESOLVE_KIND_RES => Some(Self::Resource),
            RESOLVE_KIND_EVENT => Some(Self::Event),
            RESOLVE_KIND_MSG => Some(Self::Message),
            RESOLVE_KIND_REL => Some(Self::Relation),
            RESOLVE_KIND_STATE => Some(Self::State),
            RESOLVE_KIND_FN => Some(Self::ExportedFn),
            _ => None,
        }
    }
}

/// Narrower classification for `ComponentDesc.flags` — excludes `ExportedFn` by construction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CompDescKind {
    Component,
    Resource,
    Event,
    Message,
    Relation,
    State,
}

impl CompDescKind {
    /// Classifies `ComponentDesc.flags` into the appropriate ECS kind (defaulting to `Component`).
    fn from_flags(flags: u32) -> Self {
        if (flags & COMP_FLAG_RESOURCE) != 0 {
            Self::Resource
        } else if (flags & (COMP_FLAG_GLOBAL_EVENT | COMP_FLAG_ENTITY_EVENT)) != 0 {
            Self::Event
        } else if (flags & COMP_FLAG_MESSAGE) != 0 {
            Self::Message
        } else if (flags & COMP_FLAG_RELATION) != 0 {
            Self::Relation
        } else if (flags & COMP_FLAG_STATE) != 0 {
            Self::State
        } else {
            Self::Component
        }
    }

    /// Converts this descriptor kind into its corresponding [`HandleKind`].
    fn as_handle_kind(self) -> HandleKind {
        match self {
            Self::Component => HandleKind::Component,
            Self::Resource => HandleKind::Resource,
            Self::Event => HandleKind::Event,
            Self::Message => HandleKind::Message,
            Self::Relation => HandleKind::Relation,
            Self::State => HandleKind::State,
        }
    }
}

/// Owned metadata for a single field in a registered POD component or resource (used for migration).
#[derive(Clone, Debug)]
pub(crate) struct RegisteredField {
    pub(crate) name: String,
    pub(crate) type_hash: u64,
    pub(crate) type_tag: u32,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

/// Host metadata stored per registered 1-based [`HandleId`].
#[derive(Clone, Debug)]
pub(crate) struct RegisteredEntry {
    pub(crate) handle: HandleId,
    pub(crate) name: String,
    pub(crate) kind: HandleKind,
    pub(crate) schema_hash: u64,
    pub(crate) size: usize,
    pub(crate) align: usize,
    pub(crate) storage_type: StorageType,
    pub(crate) comp_flags: u32,
    pub(crate) comp_id: Option<ComponentId>,
    pub(crate) default_bytes: PodBytes,
    pub(crate) fields: Vec<RegisteredField>,
    pub(crate) required_comps: Vec<HandleId>,
    pub(crate) required_closure: Vec<HandleId>,
    pub(crate) builtin_default_fn: Option<fn() -> PodBytes>,
}

impl RegisteredEntry {
    /// Creates a baseline [`RegisteredEntry`] with `HandleId::INVALID` and `align >= 1`.
    fn new(name: impl Into<String>, kind: HandleKind, size: usize, align: usize) -> Self {
        Self {
            handle: HandleId::INVALID,
            name: name.into(),
            kind,
            schema_hash: 0,
            size,
            align: align.max(1),
            storage_type: StorageType::Table,
            comp_flags: 0,
            comp_id: None,
            default_bytes: PodBytes::empty(),
            fields: Vec::new(),
            required_comps: Vec::new(),
            required_closure: Vec::new(),
            builtin_default_fn: None,
        }
    }
}

/// Host resource storing all built-in and dynamic module handles.
///
/// Handles are 1-based (`HandleId(0)` is `INVALID`), indexing `entries[handle.0 - 1]`.
/// `exported_snapshot` holds an immutable `Arc` copy of the Slot 11 dispatch table so parallel
/// system invocations read exported function pointers with zero locking or per-call atomics.
#[derive(Resource, Default)]
pub(crate) struct KalpaHostRegistry {
    entries: Vec<RegisteredEntry>,
    by_name: HashMap<(HandleKind, String), HandleId>,
    by_comp_id: HashMap<ComponentId, HandleId>,
    exported_fns: Vec<Option<ExportedEntryFn>>,
    exported_snapshot: Arc<Vec<Option<ExportedEntryFn>>>,
    enum_variants: HashMap<u64, Vec<String>>,
    cached_meta: Vec<KalpaTypeMeta>,
    pub(crate) app_exit_handle: HandleId,
    pub(crate) entity_name_handle: HandleId,
    pub(crate) child_of_handle: HandleId,
}

impl KalpaHostRegistry {
    /// Pre-registers all built-in Bevy and Kalpa components, resources, relations, and messages.
    pub(crate) fn init_builtins(&mut self, world: &mut World) {
        if !self.entries.is_empty() {
            return;
        }

        macro_rules! builtin_comps {
            ($($ty:ty => $name:literal),* $(,)?) => {
                $(self.register_builtin_comp::<$ty>(world, $name, default_pod_of::<$ty>);)*
            };
        }

        builtin_comps!(
            Transform => "Transform",
            GlobalTransform => "GlobalTransform",
            SurfaceParams => "SurfaceParams",
            ShaderUniforms => "ShaderUniforms",
            SurfaceAssets => "SurfaceAssets",
            MeshSource => "MeshSource",
            LightParams => "LightParams",
            CameraParams => "CameraParams",
        );

        self.entity_name_handle = self.register_builtin_comp::<EntityName>(
            world,
            "EntityName",
            default_pod_of::<EntityName>,
        );

        let despawn_h = self.register_builtin_comp::<KalpaDespawnOnExit>(
            world,
            "KalpaDespawnOnExit",
            zeroed_pod_of::<KalpaDespawnOnExit>,
        );
        self.by_name.insert(
            (HandleKind::Component, "DespawnOnExit".to_owned()),
            despawn_h,
        );

        let child_of_h =
            self.register_builtin_comp::<ChildOf>(world, "ChildOf", zeroed_pod_of::<ChildOf>);
        self.child_of_handle = child_of_h;
        self.by_name
            .insert((HandleKind::Relation, "ChildOf".to_owned()), child_of_h);

        self.register_builtin_res::<FrameTime>(world, "FrameTime");
        self.register_builtin_res::<InputSnapshot>(world, "InputSnapshot");
        self.register_builtin_res::<TransformLayoutRes>(world, "TransformLayout");

        let mut app_exit = RegisteredEntry::new("AppExit", HandleKind::Message, 1, 1);
        app_exit.comp_flags = COMP_FLAG_MESSAGE;
        app_exit.default_bytes = PodBytes::zeroed(1);
        self.app_exit_handle = self.alloc_entry(app_exit);
        self.rebuild_type_meta_cache();
    }

    /// Registers a built-in Rust `T: Component` and captures its storage type and default builder.
    fn register_builtin_comp<T: Component>(
        &mut self,
        world: &mut World,
        name: &str,
        default_fn: fn() -> PodBytes,
    ) -> HandleId {
        let comp_id = world.register_component::<T>();
        let storage_type = world
            .components()
            .get_info(comp_id)
            .map_or(StorageType::Table, |info| info.storage_type());
        let mut entry =
            RegisteredEntry::new(name, HandleKind::Component, size_of::<T>(), align_of::<T>());
        entry.storage_type = storage_type;
        entry.comp_flags = if storage_type == StorageType::SparseSet {
            COMP_FLAG_SPARSE
        } else {
            0
        };
        entry.comp_id = Some(comp_id);
        entry.builtin_default_fn = Some(default_fn);
        self.alloc_entry(entry)
    }

    /// Initializes and registers a built-in Rust `T: Resource + Default`.
    fn register_builtin_res<T: Resource + Default>(
        &mut self,
        world: &mut World,
        name: &str,
    ) -> HandleId {
        let comp_id = world.init_resource::<T>();
        let mut entry =
            RegisteredEntry::new(name, HandleKind::Resource, size_of::<T>(), align_of::<T>());
        entry.comp_flags = COMP_FLAG_RESOURCE;
        entry.comp_id = Some(comp_id);
        self.alloc_entry(entry)
    }

    /// Assigns the next 1-based [`HandleId`] and indexes `entry` by handle, `comp_id`, and name.
    fn alloc_entry(&mut self, mut entry: RegisteredEntry) -> HandleId {
        let handle = HandleId((self.entries.len() + 1) as u32);
        entry.handle = handle;
        if let Some(comp_id) = entry.comp_id {
            self.by_comp_id.insert(comp_id, handle);
        }
        self.by_name
            .insert((entry.kind, entry.name.clone()), handle);
        if self.exported_fns.len() <= handle.0 as usize {
            self.exported_fns.resize(handle.0 as usize + 1, None);
        }
        self.entries.push(entry);
        handle
    }

    /// Returns the immutable [`RegisteredEntry`] for a 1-based [`HandleId`].
    pub(crate) fn get(&self, handle: HandleId) -> Option<&RegisteredEntry> {
        let idx = handle.0.checked_sub(1)? as usize;
        self.entries.get(idx)
    }

    /// Returns the mutable [`RegisteredEntry`] for a 1-based [`HandleId`].
    pub(crate) fn get_mut(&mut self, handle: HandleId) -> Option<&mut RegisteredEntry> {
        let idx = handle.0.checked_sub(1)? as usize;
        self.entries.get_mut(idx)
    }

    /// Resolves `(kind, name)` and checks `expected_hash` (when non-zero) for Slot 1 (`resolve_handle`).
    pub(crate) fn resolve(
        &self,
        kind: HandleKind,
        name: &str,
        expected_hash: u64,
    ) -> Result<HandleId, KalpaResult> {
        let handle = self
            .lookup_by_name(kind, name)
            .ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let entry = self.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if expected_hash != 0 && entry.schema_hash != 0 && entry.schema_hash != expected_hash {
            return Err(KalpaResult::ERR_SCHEMA_MISMATCH);
        }
        Ok(handle)
    }

    /// Looks up a registered [`HandleId`] by `(kind, name)`.
    pub(crate) fn lookup_by_name(&self, kind: HandleKind, name: &str) -> Option<HandleId> {
        self.by_name.get(&(kind, name.to_owned())).copied()
    }

    /// Registers a new `HandleKind::State` entry or returns the existing [`HandleId`] on reload.
    pub(crate) fn register_or_reuse_state(&mut self, name: &str) -> HandleId {
        if let Some(h) = self.lookup_by_name(HandleKind::State, name) {
            return h;
        }
        let mut entry =
            RegisteredEntry::new(name, HandleKind::State, size_of::<u32>(), align_of::<u32>());
        entry.comp_flags = COMP_FLAG_STATE;
        entry.default_bytes = PodBytes::zeroed(size_of::<u32>());
        self.alloc_entry(entry)
    }

    /// Registers or updates a Slot 11 exported function pointer under `name`.
    pub(crate) fn register_exported_fn(
        &mut self,
        name: &str,
        sig_hash: u64,
        func: ExportedEntryFn,
    ) -> HandleId {
        let handle = if let Some(existing) = self.lookup_by_name(HandleKind::ExportedFn, name) {
            if let Some(entry) = self.get_mut(existing) {
                entry.schema_hash = sig_hash;
            }
            existing
        } else {
            let mut entry = RegisteredEntry::new(name, HandleKind::ExportedFn, 0, 1);
            entry.schema_hash = sig_hash;
            self.alloc_entry(entry)
        };
        if self.exported_fns.len() <= handle.0 as usize {
            self.exported_fns.resize(handle.0 as usize + 1, None);
        }
        self.exported_fns[handle.0 as usize] = Some(func);
        handle
    }

    /// Clears a Slot 11 dispatch slot so disarmed/removed exports return `ERR_NOT_FOUND`.
    pub(crate) fn clear_exported_fn(&mut self, handle: HandleId) {
        if let Some(slot) = self.exported_fns.get_mut(handle.0 as usize) {
            *slot = None;
        }
    }

    /// Publishes a fresh immutable `Arc` snapshot of the Slot 11 dispatch table.
    pub(crate) fn refresh_exported_snapshot(&mut self) {
        self.exported_snapshot = Arc::new(self.exported_fns.clone());
    }

    /// Maps a Bevy `ComponentId` back to its Kalpa [`HandleId`], if registered.
    pub(crate) fn get_handle_for_comp_id(&self, comp_id: ComponentId) -> Option<HandleId> {
        self.by_comp_id.get(&comp_id).copied()
    }

    /// Returns the immutable Slot 11 dispatch table snapshot for lock-free worker reads.
    pub(crate) fn exported_snapshot(&self) -> Arc<Vec<Option<ExportedEntryFn>>> {
        Arc::clone(&self.exported_snapshot)
    }

    /// Pure validation of `ComponentDesc` entries before mutating any world/registry state.
    pub(crate) fn validate_components(
        &self,
        descs: &[ComponentDesc],
    ) -> Result<(), (KalpaResult, String)> {
        for desc in descs {
            let name = str_from_view(desc.name)
                .map_err(|_| (KalpaResult::ERR_INVALID_ARG, String::new()))?;
            if name.is_empty() {
                return Err((KalpaResult::ERR_INVALID_ARG, String::new()));
            }
            let align = desc.align.max(1) as usize;
            let size = desc.size as usize;
            if !align.is_power_of_two() || (size > 0 && !size.is_multiple_of(align)) {
                return Err((KalpaResult::ERR_INVALID_ARG, name.to_owned()));
            }
            let kind = CompDescKind::from_flags(desc.flags);
            if kind == CompDescKind::Relation && (size != 8 || align != 8) {
                return Err((KalpaResult::ERR_INVALID_ARG, name.to_owned()));
            }
            // Resizing or changing flags on a live component/relation is disallowed without soft reset.
            if matches!(kind, CompDescKind::Component | CompDescKind::Relation)
                && let Some(existing) = self.lookup_by_name(kind.as_handle_kind(), name)
                && let Some(entry) = self.get(existing)
                && (entry.schema_hash != desc.schema_hash
                    || entry.size != size
                    || entry.align != align
                    || entry.comp_flags != desc.flags)
            {
                return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name.to_owned()));
            }
            if (desc.field_count > 0 && desc.fields.is_null())
                || (desc.required_count > 0 && desc.required_comps.is_null())
            {
                return Err((KalpaResult::ERR_NULL_PTR, name.to_owned()));
            }
        }
        Ok(())
    }

    /// Commits validated `ComponentDesc` declarations and intra-module `required_comps`.
    pub(crate) fn commit_components(
        &mut self,
        world: &mut World,
        descs: &[ComponentDesc],
    ) -> Result<Vec<HandleId>, (KalpaResult, String)> {
        let mut local_handles = Vec::with_capacity(descs.len());
        for desc in descs {
            let name = str_from_view(desc.name)
                .map_err(|_| (KalpaResult::ERR_INVALID_ARG, String::new()))?
                .to_owned();
            let align = desc.align.max(1) as usize;
            let size = desc.size as usize;
            let fields = read_fields(desc)?;
            // SAFETY: Guest `ComponentDesc` contract guarantees `default_bytes` (when non-null)
            // is readable for `size` bytes.
            let default_bytes = unsafe { PodBytes::from_raw_or_zeroed(desc.default_bytes, size) };
            let kind = CompDescKind::from_flags(desc.flags);

            let handle = match kind {
                CompDescKind::Resource => self
                    .register_or_migrate_resource(
                        world,
                        &name,
                        desc.schema_hash,
                        size,
                        align,
                        default_bytes,
                        fields,
                    )
                    .map_err(|r| (r, name.clone()))?,
                CompDescKind::Component => {
                    let storage = if (desc.flags & COMP_FLAG_SPARSE) != 0 {
                        StorageType::SparseSet
                    } else {
                        StorageType::Table
                    };
                    self.register_or_reuse_comp_or_rel(
                        world,
                        HandleKind::Component,
                        name,
                        desc,
                        size,
                        align,
                        storage,
                        default_bytes,
                        fields,
                    )?
                }
                CompDescKind::Relation => self.register_or_reuse_comp_or_rel(
                    world,
                    HandleKind::Relation,
                    name,
                    desc,
                    8,
                    8,
                    StorageType::Table,
                    default_bytes,
                    fields,
                )?,
                CompDescKind::Event | CompDescKind::Message => {
                    let hkind = kind.as_handle_kind();
                    if let Some(existing) = self.lookup_by_name(hkind, &name) {
                        if let Some(entry) = self.get(existing)
                            && (entry.schema_hash != desc.schema_hash
                                || entry.size != size
                                || entry.align != align)
                        {
                            return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name));
                        }
                        existing
                    } else {
                        let mut entry = RegisteredEntry::new(name, hkind, size, align);
                        entry.schema_hash = desc.schema_hash;
                        entry.comp_flags = desc.flags;
                        entry.default_bytes = default_bytes;
                        entry.fields = fields;
                        self.alloc_entry(entry)
                    }
                }
                CompDescKind::State => self.register_or_reuse_state(&name),
            };
            local_handles.push(handle);
        }

        // Second pass: resolve `required_comps` (including `LOCAL_COMP_HANDLE_BIT` intra-module refs).
        for (i, desc) in descs.iter().enumerate() {
            // SAFETY: Validated non-null when `required_count > 0`; `ModuleDesc` guarantees valid slice.
            let raw_reqs =
                unsafe { slice_from_raw(desc.required_comps, desc.required_count as usize) }
                    .map_err(|e| (e, String::new()))?;
            if raw_reqs.is_empty() {
                continue;
            }
            let mut resolved = Vec::with_capacity(raw_reqs.len());
            for &raw in raw_reqs {
                let target = if (raw.0 & LOCAL_COMP_HANDLE_BIT) != 0 {
                    let local_idx = (raw.0 & !LOCAL_COMP_HANDLE_BIT) as usize;
                    *local_handles
                        .get(local_idx)
                        .ok_or_else(|| (KalpaResult::ERR_INVALID_ARG, String::new()))?
                } else {
                    if self.get(raw).is_none() {
                        return Err((KalpaResult::ERR_NOT_FOUND, String::new()));
                    }
                    raw
                };
                if target == local_handles[i] {
                    return Err((KalpaResult::ERR_INVALID_ARG, String::new()));
                }
                resolved.push(target);
            }
            if let Some(entry) = self.get_mut(local_handles[i]) {
                entry.required_comps = resolved;
            }
        }

        // Reject cyclic `require(...)` chains and cache transitive closures before exposing handles.
        for &h in &local_handles {
            let closure = self
                .expand_required_closure(h)
                .map_err(|_| (KalpaResult::ERR_INVALID_ARG, String::new()))?;
            if let Some(entry) = self.get_mut(h) {
                entry.required_closure = closure;
            }
        }

        self.rebuild_type_meta_cache();
        Ok(local_handles)
    }

    /// Registers human-readable variant names for a Kratu enum keyed by its `FieldDesc::type_hash`.
    #[cfg(feature = "kratu-jit")]
    pub(crate) fn set_enum_variants(&mut self, type_hash: u64, variants: Vec<String>) {
        if !variants.is_empty() {
            self.enum_variants.insert(type_hash, variants);
        }
    }

    /// Rebuilds the zero-alloc [`KalpaTypeMeta`] slice returned by [`KalpaInspectorExt::kalpa_types`].
    pub(crate) fn rebuild_type_meta_cache(&mut self) {
        self.cached_meta.clear();
        for entry in &self.entries {
            if !matches!(entry.kind, HandleKind::Component | HandleKind::Resource) {
                continue;
            }
            let fields = entry
                .fields
                .iter()
                .map(|f| KalpaFieldMeta {
                    name: f.name.clone(),
                    type_hash: f.type_hash,
                    type_tag: f.type_tag,
                    offset: f.offset,
                    size: f.size,
                    enum_variants: self
                        .enum_variants
                        .get(&f.type_hash)
                        .cloned()
                        .unwrap_or_default(),
                })
                .collect();
            let mut default_bytes = vec![0u8; entry.size];
            if !entry.default_bytes.is_empty() && entry.default_bytes.as_slice().len() == entry.size
            {
                if entry.fields.is_empty() {
                    // SAFETY: Built-in `kalpa_sync` / host POD types with zero fields have zero
                    // uninitialized padding, or `MaybeUninit<u8>` bytes initialized by `default_pod_of`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            entry.default_bytes.as_slice().as_ptr().cast::<u8>(),
                            default_bytes.as_mut_ptr(),
                            entry.size,
                        );
                    }
                } else {
                    for f in &entry.fields {
                        let start = f.offset as usize;
                        let end = start.saturating_add(f.size as usize);
                        if end <= entry.size {
                            // SAFETY: Logical field range `start..end` inside `default_bytes` is initialized.
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    entry
                                        .default_bytes
                                        .as_slice()
                                        .as_ptr()
                                        .add(start)
                                        .cast::<u8>(),
                                    default_bytes.as_mut_ptr().add(start),
                                    end - start,
                                );
                            }
                        }
                    }
                }
            }
            self.cached_meta.push(KalpaTypeMeta {
                handle: entry.handle,
                name: entry.name.clone(),
                is_resource: entry.kind == HandleKind::Resource,
                is_tag: entry.kind == HandleKind::Component && entry.size == 0,
                schema_hash: entry.schema_hash,
                size: entry.size,
                align: entry.align,
                fields,
                default_bytes,
            });
        }
    }

    /// Returns the cached type metadata slice for zero-allocation UI reads.
    pub(crate) fn cached_type_meta(&self) -> &[KalpaTypeMeta] {
        &self.cached_meta
    }

    /// Registers a new POD component/relation or validates schema equality when reusing an existing one.
    #[allow(clippy::too_many_arguments)]
    fn register_or_reuse_comp_or_rel(
        &mut self,
        world: &mut World,
        kind: HandleKind,
        name: String,
        desc: &ComponentDesc,
        size: usize,
        align: usize,
        storage_type: StorageType,
        default_bytes: PodBytes,
        fields: Vec<RegisteredField>,
    ) -> Result<HandleId, (KalpaResult, String)> {
        if let Some(existing) = self.lookup_by_name(kind, &name) {
            if let Some(entry) = self.get(existing)
                && (entry.schema_hash != desc.schema_hash
                    || entry.size != size
                    || entry.align != align)
            {
                return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name));
            }
            if kind == HandleKind::Component
                && let Some(entry) = self.get_mut(existing)
            {
                entry.default_bytes = default_bytes;
                entry.fields = fields;
            }
            return Ok(existing);
        }
        let comp_id = register_pod_component(world, name.clone(), storage_type, size, align)
            .map_err(|r| (r, name.clone()))?;
        let mut entry = RegisteredEntry::new(name, kind, size, align);
        entry.schema_hash = desc.schema_hash;
        entry.storage_type = storage_type;
        entry.comp_flags = desc.flags;
        entry.comp_id = Some(comp_id);
        entry.default_bytes = default_bytes;
        entry.fields = fields;
        Ok(self.alloc_entry(entry))
    }

    /// Registers a singleton POD `resource`, reusing unchanged schemas or migrating matching
    /// `(name, type_hash, size)` fields in place / onto a resized resource entity on hot reload.
    #[allow(clippy::too_many_arguments)]
    fn register_or_migrate_resource(
        &mut self,
        world: &mut World,
        name: &str,
        schema_hash: u64,
        size: usize,
        align: usize,
        default_bytes: PodBytes,
        fields: Vec<RegisteredField>,
    ) -> Result<HandleId, KalpaResult> {
        if let Some(existing) = self.lookup_by_name(HandleKind::Resource, name) {
            let old = self
                .get(existing)
                .ok_or(KalpaResult::ERR_NOT_FOUND)?
                .clone();
            let old_comp_id = old.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if old.schema_hash == schema_hash && old.size == size && old.align == align {
                // Unchanged schema: reuse live singleton entity without clobbering runtime values.
                if let Some(entry) = self.get_mut(existing) {
                    entry.default_bytes = default_bytes;
                    entry.fields = fields;
                }
                return Ok(existing);
            }

            // Schema changed on singleton `resource`: copy matching `(name, type_hash, size)` fields
            // from the live instance on top of the new `default_bytes`.
            let old_live = read_live_resource_bytes(world, old_comp_id, old.size);
            let mut migrated = default_bytes.clone();
            if let Some(old_buf) = old_live.as_ref() {
                migrate_pod_fields(
                    &old.fields,
                    old_buf.as_slice(),
                    &fields,
                    migrated.as_mut_slice(),
                );
            }

            if old.size == size && old.align == align {
                if old_live.is_some() {
                    write_live_resource_bytes(world, old_comp_id, migrated.as_slice());
                }
            } else {
                let new_comp_id = register_pod_component(
                    world,
                    name.to_owned(),
                    StorageType::Table,
                    size,
                    align,
                )?;
                let had_live = world.remove_resource_by_id(old_comp_id);
                if had_live {
                    insert_dynamic_resource_bytes(world, new_comp_id, migrated.as_slice(), align)?;
                }
                self.by_comp_id.insert(new_comp_id, existing);
                if let Some(entry) = self.get_mut(existing) {
                    entry.comp_id = Some(new_comp_id);
                }
            }

            if let Some(entry) = self.get_mut(existing) {
                entry.schema_hash = schema_hash;
                entry.size = size;
                entry.align = align;
                entry.default_bytes = default_bytes;
                entry.fields = fields;
            }
            return Ok(existing);
        }

        let comp_id =
            register_pod_component(world, name.to_owned(), StorageType::Table, size, align)?;
        // Seed the new singleton immediately from `default_bytes` so systems can read it on frame 1.
        insert_dynamic_resource_bytes(world, comp_id, default_bytes.as_slice(), align)?;
        let mut entry = RegisteredEntry::new(name, HandleKind::Resource, size, align);
        entry.schema_hash = schema_hash;
        entry.comp_flags = COMP_FLAG_RESOURCE;
        entry.comp_id = Some(comp_id);
        entry.default_bytes = default_bytes;
        entry.fields = fields;
        Ok(self.alloc_entry(entry))
    }

    /// Returns the precomputed transitive `required_comps` slice for `root` with zero allocation.
    pub(crate) fn required_closure(&self, root: HandleId) -> &[HandleId] {
        self.get(root)
            .map_or(&[], |entry| entry.required_closure.as_slice())
    }

    /// Expands transitive `required_comps` for `root` in dependency-safe order, rejecting cycles.
    pub(crate) fn expand_required_closure(
        &self,
        root: HandleId,
    ) -> Result<Vec<HandleId>, KalpaResult> {
        let entry = self.get(root).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if entry.required_comps.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut visiting = HashSet::new();
        let mut visited = HashSet::new();
        self.visit_required(root, &mut visiting, &mut visited, &mut out)?;
        Ok(out)
    }

    /// Recursive DFS helper for [`Self::expand_required_closure`], detecting `require(...)` cycles.
    fn visit_required(
        &self,
        cur: HandleId,
        visiting: &mut HashSet<HandleId>,
        visited: &mut HashSet<HandleId>,
        out: &mut Vec<HandleId>,
    ) -> Result<(), KalpaResult> {
        let entry = self.get(cur).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if !visiting.insert(cur) {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        for &req in &entry.required_comps {
            if !visited.contains(&req) {
                self.visit_required(req, visiting, visited, out)?;
                out.push(req);
            }
        }
        visiting.remove(&cur);
        visited.insert(cur);
        Ok(())
    }

    /// Produces default POD bytes for `handle` (built-in constructor, `default_bytes`, or zeros).
    pub(crate) fn default_bytes_for(&self, handle: HandleId) -> Option<PodBytes> {
        let entry = self.get(handle)?;
        if let Some(f) = entry.builtin_default_fn {
            return Some(f());
        }
        if !entry.default_bytes.is_empty() {
            return Some(entry.default_bytes.clone());
        }
        Some(PodBytes::zeroed(entry.size))
    }
}

// ---------------------------------------------------------------------------
// Dynamic Bevy Component/Resource Helpers & Field-Wise POD Migration
// ---------------------------------------------------------------------------

/// Registers a POD component, relation, or resource into Bevy's [`World`] with `drop = None`.
///
/// Dense (`StorageType::Table`) entries enable Bevy 0.20's per-column `summary_tick` so unchanged
/// archetypes can be skipped in O(1) before invoking `ChunkCallbackFn`.
fn register_pod_component(
    world: &mut World,
    name: String,
    storage_type: StorageType,
    size: usize,
    align: usize,
) -> Result<ComponentId, KalpaResult> {
    let layout = Layout::from_size_align(size, align).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
    let summary_tick = storage_type == StorageType::Table;
    // SAFETY: Kalpa dynamic components/resources/relations are plain POD bytes (`drop = None`),
    // safe to send and share across threads (`is_send_and_sync = true`), and `layout` was just
    // validated by `Layout::from_size_align`.
    let descriptor = unsafe {
        ComponentDescriptor::new_with_layout(
            name,
            storage_type,
            layout,
            None,
            true,
            summary_tick,
            ComponentCloneBehavior::Default,
            None,
        )
    };
    Ok(world.register_component_with_descriptor(descriptor))
}

/// Copies matching `(name, type_hash, size)` fields from `old_buf` into `new_buf`.
pub(crate) fn migrate_pod_fields(
    old_fields: &[RegisteredField],
    old_buf: &[MaybeUninit<u8>],
    new_fields: &[RegisteredField],
    new_buf: &mut [MaybeUninit<u8>],
) {
    for nf in new_fields {
        let Some(of) = old_fields
            .iter()
            .find(|of| of.name == nf.name && of.type_hash == nf.type_hash && of.size == nf.size)
        else {
            continue;
        };
        let sz = nf.size as usize;
        let old_start = of.offset as usize;
        let new_start = nf.offset as usize;
        if let (Some(old_end), Some(new_end)) =
            (old_start.checked_add(sz), new_start.checked_add(sz))
            && old_end <= old_buf.len()
            && new_end <= new_buf.len()
        {
            new_buf[new_start..new_end].copy_from_slice(&old_buf[old_start..old_end]);
        }
    }
}

/// Inserts or updates a dynamic Bevy singleton resource from raw POD bytes without duplicating
/// Bevy's `IsResource` entity on reloads.
pub(crate) fn insert_dynamic_resource_bytes(
    world: &mut World,
    comp_id: ComponentId,
    bytes: &[MaybeUninit<u8>],
    align: usize,
) -> Result<(), KalpaResult> {
    let existing = world.resource_entities().get(comp_id);
    let entity = existing.unwrap_or_else(|| world.spawn_empty().id());
    let is_res_id = world.register_component::<IsResource>();
    let mut aligned = AlignedPodBuf::from_pod(bytes, align)?;
    let mut em = world
        .get_entity_mut(entity)
        .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
    let ptr = aligned.owning_ptr();
    if existing.is_some() {
        // SAFETY: `ptr` owns `bytes.len()` aligned POD bytes matching `comp_id`'s layout.
        unsafe { em.insert_by_ids(&[comp_id], core::iter::once(ptr)) };
    } else {
        let mut is_res = ManuallyDrop::new(IsResource::new(comp_id));
        let is_res_ptr = NonNull::from(&mut *is_res).cast::<u8>();
        // SAFETY: `is_res_ptr` owns an initialized `IsResource` moved into Bevy (preventing
        // double-drop via `ManuallyDrop`), and `ptr` owns `bytes.len()` aligned POD bytes for `comp_id`.
        unsafe {
            em.insert_by_ids(
                &[is_res_id, comp_id],
                [OwningPtr::new(is_res_ptr), ptr].into_iter(),
            );
        }
    }
    Ok(())
}

/// Snapshots raw bytes from a live singleton resource into a padding-safe [`PodBytes`].
fn read_live_resource_bytes(world: &World, comp_id: ComponentId, size: usize) -> Option<PodBytes> {
    let ptr = world.get_resource_by_id(comp_id)?;
    let mut out = vec![MaybeUninit::<u8>::uninit(); size];
    if size > 0 {
        // SAFETY: `ptr` points to `size` readable bytes of the live resource `comp_id`; copying
        // into `MaybeUninit<u8>` is sound even if the resource contains uninitialized padding.
        unsafe {
            ptr::copy_nonoverlapping(
                ptr.as_ptr().cast::<MaybeUninit<u8>>(),
                out.as_mut_ptr(),
                size,
            );
        }
    }
    Some(PodBytes(out))
}

/// Overwrites an existing live singleton resource in place with raw POD bytes.
pub(crate) fn write_live_resource_bytes(
    world: &mut World,
    comp_id: ComponentId,
    bytes: &[MaybeUninit<u8>],
) {
    if let Some(mut res_mut) = world.get_resource_mut_by_id(comp_id)
        && !bytes.is_empty()
    {
        let dst = res_mut.as_mut().as_ptr().cast::<MaybeUninit<u8>>();
        // SAFETY: `dst` points to `bytes.len()` writable bytes of the live resource `comp_id`
        // and cannot overlap the caller-owned `bytes` slice.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    }
}

/// Captures `T::default()` as padding-safe [`PodBytes`] for built-in components.
fn default_pod_of<T: Default>() -> PodBytes {
    PodBytes::from_value(T::default())
}

/// Captures `size_of::<T>()` zeroed [`PodBytes`] for built-in components without `Default`.
fn zeroed_pod_of<T>() -> PodBytes {
    PodBytes::zeroed(size_of::<T>())
}

/// Decodes the `FieldDesc` slice attached to `desc` into owned [`RegisteredField`] metadata.
fn read_fields(desc: &ComponentDesc) -> Result<Vec<RegisteredField>, (KalpaResult, String)> {
    // SAFETY: Caller validated `desc.fields` is non-null when `field_count > 0`, and `ModuleDesc`
    // guarantees a valid slice of `field_count` initialized `FieldDesc` items.
    let raw = unsafe { slice_from_raw(desc.fields, desc.field_count as usize) }
        .map_err(|e| (e, String::new()))?;
    let mut out = Vec::with_capacity(raw.len());
    for f in raw {
        let fname = str_from_view(f.name)
            .map_err(|_| (KalpaResult::ERR_INVALID_ARG, String::new()))?
            .to_owned();
        out.push(RegisteredField {
            name: fname,
            type_hash: f.type_hash,
            type_tag: f.type_tag,
            offset: f.offset,
            size: f.size,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Double-Buffered Persistent Message Queues & Relation Edge Index
// ---------------------------------------------------------------------------

/// Contiguous double-buffered POD message queue (`buf_a` = previous frame, `buf_b` = current frame).
///
/// Messages survive two frames (swapped in `Last`), matching Bevy's `Events`/`Messages` contract
/// so every system sees each published message exactly once via its persistent cursor.
#[derive(Debug)]
pub(crate) struct MessageChannel {
    pub(crate) elem_size: usize,
    pub(crate) start_a: usize,
    pub(crate) buf_a: Vec<u8>,
    pub(crate) start_b: usize,
    pub(crate) buf_b: Vec<u8>,
    pub(crate) total_count: usize,
}

/// Computed `(buf_a, buf_b)` unread slice offsets and advanced reader cursor.
struct UnreadWindow {
    a_skip: usize,
    a_avail: usize,
    b_skip: usize,
    b_avail: usize,
    next_cursor: usize,
}

impl MessageChannel {
    /// Creates an empty message channel for fixed-size `elem_size` POD messages.
    fn new(elem_size: usize) -> Self {
        Self {
            elem_size,
            start_a: 0,
            buf_a: Vec::new(),
            start_b: 0,
            buf_b: Vec::new(),
            total_count: 0,
        }
    }

    /// Appends one serialized message (`bytes.len() == self.elem_size`) into `buf_b`.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<(), KalpaResult> {
        if bytes.len() != self.elem_size {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        self.buf_b.extend_from_slice(bytes);
        self.total_count = self.total_count.saturating_add(1);
        Ok(())
    }

    /// Rotates `buf_b -> buf_a` and clears `buf_b` at the end of `Last`.
    pub(crate) fn swap_buffers(&mut self) {
        core::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.start_a = self.start_b;
        self.buf_b.clear();
        self.start_b = self.total_count;
    }

    /// Computes unread element windows across `(buf_a, buf_b)`, clamped to `isize::MAX / elem_size`
    /// so slice byte lengths can never overflow pointer arithmetic.
    fn unread_window(&self, cursor: usize) -> UnreadWindow {
        let nz = NonZeroUsize::new(self.elem_size);
        let len_a = nz.map_or_else(
            || self.start_b.saturating_sub(self.start_a),
            |e| self.buf_a.len() / e.get(),
        );
        let len_b = nz.map_or_else(
            || self.total_count.saturating_sub(self.start_b),
            |e| self.buf_b.len() / e.get(),
        );
        let max_elems = nz.map_or(usize::MAX, |e| (isize::MAX as usize) / e.get());

        let clamped = cursor.max(self.start_a).min(self.total_count);
        let a_skip = clamped.saturating_sub(self.start_a).min(len_a);
        let a_avail = len_a.saturating_sub(a_skip).min(max_elems);
        let b_skip = clamped.saturating_sub(self.start_b).min(len_b);
        let b_avail = len_b.saturating_sub(b_skip).min(max_elems);
        UnreadWindow {
            a_skip,
            a_avail,
            b_skip,
            b_avail,
            next_cursor: clamped.saturating_add(a_avail).saturating_add(b_avail),
        }
    }

    /// Returns `(slice_a, slice_b, next_cursor)` for non-ZST message payloads.
    pub(crate) fn unread_slices(&mut self, cursor: usize) -> (&mut [u8], &mut [u8], usize) {
        let w = self.unread_window(cursor);
        let slice_a = if self.elem_size == 0 || w.a_avail == 0 {
            &mut [][..]
        } else {
            let start = w.a_skip * self.elem_size;
            &mut self.buf_a[start..start + w.a_avail * self.elem_size]
        };
        let slice_b = if self.elem_size == 0 || w.b_avail == 0 {
            &mut [][..]
        } else {
            let start = w.b_skip * self.elem_size;
            &mut self.buf_b[start..start + w.b_avail * self.elem_size]
        };
        (slice_a, slice_b, w.next_cursor)
    }

    /// Returns `(count_a, count_b, next_cursor)` for zero-sized (`elem_size == 0`) message types.
    pub(crate) fn unread_zst_counts(&self, cursor: usize) -> (usize, usize, usize) {
        let w = self.unread_window(cursor);
        (w.a_avail, w.b_avail, w.next_cursor)
    }
}

/// Persistent cursor key `(module_name, system_name, msg_schema_hash)` surviving hot reloads.
#[cfg(any(test, miri, kani))]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MessageCursorKey {
    pub(crate) mod_name: String,
    pub(crate) sys_name: String,
    pub(crate) msg_schema_hash: u64,
}

/// Host resource storing all contiguous POD message queues and persistent reader cursors.
#[derive(Resource, Default, Debug)]
pub(crate) struct DynamicMessageQueues {
    channels: HashMap<HandleId, MessageChannel>,
    cursors: HashMap<String, HashMap<String, HashMap<u64, usize>>>,
}

impl DynamicMessageQueues {
    /// Creates a [`MessageChannel`] for `handle` if one does not already exist.
    pub(crate) fn ensure_channel(&mut self, handle: HandleId, elem_size: usize, _schema_hash: u64) {
        self.channels
            .entry(handle)
            .or_insert_with(|| MessageChannel::new(elem_size));
    }

    /// Appends one message payload to `handle`, lazily initializing its channel if needed.
    pub(crate) fn push(
        &mut self,
        handle: HandleId,
        elem_size: usize,
        schema_hash: u64,
        bytes: &[u8],
    ) -> Result<(), KalpaResult> {
        self.ensure_channel(handle, elem_size, schema_hash);
        let ch = self
            .channels
            .get_mut(&handle)
            .ok_or(KalpaResult::ERR_NOT_FOUND)?;
        ch.push(bytes)
    }

    /// Returns the last read message index for `(mod_name, sys_name, msg_schema_hash)` with zero allocation.
    pub(crate) fn cursor_for(&self, mod_name: &str, sys_name: &str, msg_schema_hash: u64) -> usize {
        self.cursors
            .get(mod_name)
            .and_then(|by_sys| by_sys.get(sys_name))
            .and_then(|by_hash| by_hash.get(&msg_schema_hash))
            .copied()
            .unwrap_or(0)
    }

    /// Persists the updated message cursor for `(mod_name, sys_name, msg_schema_hash)` with zero
    /// allocation once the cursor slot already exists.
    pub(crate) fn set_cursor_for(
        &mut self,
        mod_name: &str,
        sys_name: &str,
        msg_schema_hash: u64,
        next: usize,
    ) {
        if let Some(by_sys) = self.cursors.get_mut(mod_name)
            && let Some(by_hash) = by_sys.get_mut(sys_name)
            && let Some(slot) = by_hash.get_mut(&msg_schema_hash)
        {
            *slot = next;
            return;
        }
        self.cursors
            .entry(mod_name.to_owned())
            .or_default()
            .entry(sys_name.to_owned())
            .or_default()
            .insert(msg_schema_hash, next);
    }

    /// Returns the last read message index for `key` (`0` if never read).
    #[cfg(any(test, miri, kani))]
    pub(crate) fn cursor(&self, key: &MessageCursorKey) -> usize {
        self.cursor_for(&key.mod_name, &key.sys_name, key.msg_schema_hash)
    }

    /// Mutably borrows the [`MessageChannel`] for `handle`, if registered.
    pub(crate) fn channel_mut(&mut self, handle: HandleId) -> Option<&mut MessageChannel> {
        self.channels.get_mut(&handle)
    }

    /// Rotates every registered message channel's double buffer in `Last`.
    pub(crate) fn swap_all(&mut self) {
        for ch in self.channels.values_mut() {
            ch.swap_buffers();
        }
    }
}

/// Host resource tracking directed entity relation edges `(source, rel, target)`.
#[derive(Resource, Default, Debug)]
pub(crate) struct RelationEdges {
    edges: HashSet<(Entity, HandleId, Entity)>,
}

impl RelationEdges {
    /// Records a directed relation edge `(source, rel, target)`.
    pub(crate) fn add(&mut self, source: Entity, rel: HandleId, target: Entity) {
        self.edges.insert((source, rel, target));
    }

    /// Removes a directed relation edge `(source, rel, target)`.
    pub(crate) fn remove(&mut self, source: Entity, rel: HandleId, target: Entity) {
        self.edges.remove(&(source, rel, target));
    }

    /// Returns `true` if `(source, rel, target)` is currently recorded.
    #[cfg(test)]
    pub(crate) fn contains(&self, source: Entity, rel: HandleId, target: Entity) -> bool {
        self.edges.contains(&(source, rel, target))
    }
}

// ---------------------------------------------------------------------------
// Safe Zero-Alloc World Introspection (`KalpaInspectorExt`)
// ---------------------------------------------------------------------------

/// Copies logical field bytes from an untyped live POD pointer into zero-initialized `buf`.
///
/// # Safety
/// - `src` MUST be readable for `entry.size` bytes matching `entry`'s registered layout.
unsafe fn copy_registered_pod_into(src: *const u8, entry: &RegisteredEntry, buf: &mut Vec<u8>) {
    buf.clear();
    buf.resize(entry.size, 0);
    if entry.size == 0 {
        return;
    }
    if entry.fields.is_empty() {
        // SAFETY: Zero-field built-in POD types have zero uninitialized padding.
        unsafe { ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), entry.size) };
        return;
    }
    for f in &entry.fields {
        let start = f.offset as usize;
        let len = f.size as usize;
        if let Some(end) = start.checked_add(len)
            && end <= entry.size
        {
            // SAFETY: Field range `start..end` within `src` holds initialized POD bytes.
            unsafe { ptr::copy_nonoverlapping(src.add(start), buf.as_mut_ptr().add(start), len) };
        }
    }
}

impl KalpaInspectorExt for World {
    fn kalpa_types(&self) -> &[KalpaTypeMeta] {
        self.get_resource::<KalpaHostRegistry>()
            .map_or(&[], KalpaHostRegistry::cached_type_meta)
    }

    fn entity_kalpa_handles_into(&self, entity: Entity, out: &mut Vec<HandleId>) {
        out.clear();
        let Some(reg) = self.get_resource::<KalpaHostRegistry>() else {
            return;
        };
        let Ok(ent) = self.get_entity(entity) else {
            return;
        };
        self.kalpa_archetype_handles_into(ent.archetype(), out);
        // Preserve stable HandleId order across repeated reads.
        let _ = reg;
    }

    fn kalpa_archetype_handles_into(&self, arch: &Archetype, out: &mut Vec<HandleId>) {
        out.clear();
        let Some(reg) = self.get_resource::<KalpaHostRegistry>() else {
            return;
        };
        for &comp_id in arch.components() {
            if let Some(h) = reg.get_handle_for_comp_id(comp_id) {
                out.push(h);
            }
        }
        out.sort_by_key(|h| h.0);
    }

    fn read_pod_component_into(
        &self,
        entity: Entity,
        handle: HandleId,
        buf: &mut Vec<u8>,
    ) -> Option<u32> {
        let reg = self.get_resource::<KalpaHostRegistry>()?;
        let entry = reg.get(handle)?;
        if entry.kind != HandleKind::Component && entry.kind != HandleKind::Relation {
            return None;
        }
        let comp_id = entry.comp_id?;
        let ent = self.get_entity(entity).ok()?;
        if !ent.contains_id(comp_id) {
            return None;
        }

        let tick = ent
            .get_change_ticks_by_id(comp_id)
            .map_or(0, |t| t.changed.get());

        // Handle `#[repr(Rust)]` Bevy Transform / GlobalTransform safely without reading padding.
        if entry.name == "Transform" {
            let tf = ent.get::<Transform>()?;
            buf.clear();
            buf.resize(size_of::<Transform>(), 0);
            let t_off = offset_of!(Transform, translation);
            let r_off = offset_of!(Transform, rotation);
            let s_off = offset_of!(Transform, scale);
            for (dst_off, slice) in [
                (t_off, bytemuck_f32_3(tf.translation.to_array()).as_slice()),
                (r_off, bytemuck_f32_4(tf.rotation.to_array()).as_slice()),
                (s_off, bytemuck_f32_3(tf.scale.to_array()).as_slice()),
            ] {
                if let Some(dst) = buf.get_mut(dst_off..dst_off + slice.len()) {
                    dst.copy_from_slice(slice);
                }
            }
            return Some(tick);
        }
        if entry.name == "GlobalTransform" {
            let gt = ent.get::<GlobalTransform>()?;
            let cols = gt.to_matrix().to_cols_array();
            buf.clear();
            buf.reserve(64);
            for f in cols {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            return Some(tick);
        }

        let ptr = ent.get_by_id(comp_id).ok()?;
        // SAFETY: `ptr` points to `entry.size` readable bytes for `comp_id`.
        unsafe { copy_registered_pod_into(ptr.as_ptr(), entry, buf) };
        Some(tick)
    }

    fn write_pod_component(
        &mut self,
        entity: Entity,
        handle: HandleId,
        bytes: &[u8],
    ) -> Result<u32, KalpaResult> {
        let (comp_id, expected_size, storage_type, name) = {
            let reg = self
                .get_resource::<KalpaHostRegistry>()
                .ok_or(KalpaResult::ERR_NOT_FOUND)?;
            let entry = reg.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if entry.kind != HandleKind::Component && entry.kind != HandleKind::Relation {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            let comp_id = entry.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
            (comp_id, entry.size, entry.storage_type, entry.name.clone())
        };

        if name == "GlobalTransform" {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        if bytes.len() != expected_size {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }

        if name == "Transform" {
            let t_off = offset_of!(Transform, translation);
            let r_off = offset_of!(Transform, rotation);
            let s_off = offset_of!(Transform, scale);
            let tr = read_vec3_le(bytes, t_off).ok_or(KalpaResult::ERR_INVALID_ARG)?;
            let rot = read_quat_le(bytes, r_off).ok_or(KalpaResult::ERR_INVALID_ARG)?;
            let sc = read_vec3_le(bytes, s_off).ok_or(KalpaResult::ERR_INVALID_ARG)?;
            let mut em = self
                .get_entity_mut(entity)
                .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
            let mut tf = em
                .get_mut::<Transform>()
                .ok_or(KalpaResult::ERR_NOT_FOUND)?;
            tf.translation = tr;
            tf.rotation = rot;
            tf.scale = sc;
            let tick = self
                .get_entity(entity)
                .ok()
                .and_then(|e| e.get_change_ticks::<Transform>().map(|t| t.changed.get()))
                .unwrap_or(0);
            return Ok(tick);
        }

        let this_run = self.change_tick();
        let loc = {
            let mut em = self
                .get_entity_mut(entity)
                .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
            let loc = em.location();
            let mut_untyped = em
                .get_mut_by_id(comp_id)
                .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
            let dst = mut_untyped.into_inner().as_ptr();
            if !bytes.is_empty() {
                // SAFETY: `dst` points to `bytes.len()` writable bytes of component `comp_id`.
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
            }
            loc
        };

        if storage_type == StorageType::Table
            && let Some(table) = self.storages().tables.get(loc.table_id)
            && let Some(col) = table.get_column(comp_id)
            && let Some(summary) = col.get_summary_tick()
        {
            summary.set(this_run);
        }
        Ok(this_run.get())
    }

    fn read_pod_resource_into(&self, handle: HandleId, buf: &mut Vec<u8>) -> bool {
        let Some(reg) = self.get_resource::<KalpaHostRegistry>() else {
            return false;
        };
        let Some(entry) = reg.get(handle) else {
            return false;
        };
        if entry.kind != HandleKind::Resource {
            return false;
        }
        let Some(comp_id) = entry.comp_id else {
            return false;
        };
        let Some(ptr) = self.get_resource_by_id(comp_id) else {
            return false;
        };
        // SAFETY: `ptr` points to `entry.size` readable bytes of live resource `comp_id`.
        unsafe { copy_registered_pod_into(ptr.as_ptr(), entry, buf) };
        true
    }

    fn write_pod_resource(&mut self, handle: HandleId, bytes: &[u8]) -> Result<(), KalpaResult> {
        let (comp_id, expected_size) = {
            let reg = self
                .get_resource::<KalpaHostRegistry>()
                .ok_or(KalpaResult::ERR_NOT_FOUND)?;
            let entry = reg.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if entry.kind != HandleKind::Resource {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            let comp_id = entry.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
            (comp_id, entry.size)
        };
        if bytes.len() != expected_size {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        let mut res_mut = self
            .get_resource_mut_by_id(comp_id)
            .ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if !bytes.is_empty() {
            let dst = res_mut.as_mut().as_ptr();
            // SAFETY: `dst` points to `bytes.len()` writable bytes of resource `comp_id`.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        }
        Ok(())
    }

    fn list_dynamic_states(&self) -> Vec<DynamicStateInfo> {
        self.get_resource::<DynamicStates>()
            .map_or_else(Vec::new, DynamicStates::list_states)
    }

    fn list_once_systems(&self) -> Vec<OnceSystemInfo> {
        super::lifecycle_ffi::list_once_systems_impl(self)
    }
}

fn bytemuck_f32_3(v: [f32; 3]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for (i, f) in v.into_iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
    }
    out
}

fn bytemuck_f32_4(v: [f32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, f) in v.into_iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
    }
    out
}

fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    let s = bytes.get(off..off + 4)?;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_vec3_le(bytes: &[u8], off: usize) -> Option<Vec3> {
    Some(Vec3::new(
        read_f32_le(bytes, off)?,
        read_f32_le(bytes, off + 4)?,
        read_f32_le(bytes, off + 8)?,
    ))
}

fn read_quat_le(bytes: &[u8], off: usize) -> Option<Quat> {
    let q = Quat::from_xyzw(
        read_f32_le(bytes, off)?,
        read_f32_le(bytes, off + 4)?,
        read_f32_le(bytes, off + 8)?,
        read_f32_le(bytes, off + 12)?,
    );
    Some(if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    })
}

/// Ensures unused imports (`Mat4`) do not trigger warnings if `GlobalTransform` read uses `to_matrix`.
const _: usize = size_of::<Mat4>();
