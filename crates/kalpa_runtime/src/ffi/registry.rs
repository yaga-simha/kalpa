//! Host handle registry, POD resource migration, relation edges, and persistent message queues.

use core::alloc::Layout;
use core::mem::{MaybeUninit, align_of, size_of};
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy::ecs::component::{ComponentCloneBehavior, ComponentDescriptor, ComponentId, StorageType};
use bevy::ecs::resource::IsResource;
use bevy::prelude::{Entity, GlobalTransform, Resource, Transform, World};
use bevy::ptr::OwningPtr;
use kalpa_abi::{
    COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE, COMP_FLAG_RELATION,
    COMP_FLAG_RESOURCE, COMP_FLAG_SPARSE, COMP_FLAG_STATE, ComponentDesc, ExportedEntryFn,
    HandleId, KalpaResult, LOCAL_COMP_HANDLE_BIT, RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT,
    RESOLVE_KIND_FN, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_RES, RESOLVE_KIND_STATE,
    StrView,
};

use crate::types::{EntityName, FrameTime, InputSnapshot, KalpaDespawnOnExit, TransformLayoutRes};
use crate::{CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceParams};

/// Maximum stack/inline buffer size used when passing POD values with alignment `<= 16`.
pub(crate) const MAX_POD_STACK_ALIGN: usize = 16;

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

/// Owned metadata for a single field in a registered POD component or resource.
#[derive(Clone, Debug)]
pub(crate) struct RegisteredField {
    pub(crate) name: String,
    pub(crate) type_hash: u64,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

/// Host metadata stored per registered handle.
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
    pub(crate) default_bytes: Vec<u8>,
    pub(crate) fields: Vec<RegisteredField>,
    pub(crate) required_comps: Vec<HandleId>,
    pub(crate) builtin_default_fn: Option<fn() -> Vec<u8>>,
}

/// Host resource storing all built-in and dynamic module handles.
#[derive(Resource, Default)]
pub(crate) struct KalpaHostRegistry {
    entries: Vec<RegisteredEntry>, // indexed by `handle.0 - 1`
    by_name: HashMap<(HandleKind, String), HandleId>,
    by_comp_id: HashMap<ComponentId, HandleId>,
    exported_fns: Vec<Option<ExportedEntryFn>>,
    exported_snapshot: Arc<Vec<Option<ExportedEntryFn>>>,
    pub(crate) app_exit_handle: HandleId,
    pub(crate) entity_name_handle: HandleId,
    pub(crate) child_of_handle: HandleId,
}

impl KalpaHostRegistry {
    /// Pre-registers all Slice-1 built-in Bevy and Kalpa components, resources, and messages.
    pub(crate) fn init_builtins(&mut self, world: &mut World) {
        if !self.entries.is_empty() {
            return;
        }
        self.register_builtin_comp::<Transform>(world, "Transform", default_bytes_of::<Transform>);
        self.register_builtin_comp::<GlobalTransform>(
            world,
            "GlobalTransform",
            default_bytes_of::<GlobalTransform>,
        );
        self.register_builtin_comp::<SurfaceParams>(
            world,
            "SurfaceParams",
            default_bytes_of::<SurfaceParams>,
        );
        self.register_builtin_comp::<ShaderUniforms>(
            world,
            "ShaderUniforms",
            default_bytes_of::<ShaderUniforms>,
        );
        self.register_builtin_comp::<SurfaceAssets>(
            world,
            "SurfaceAssets",
            default_bytes_of::<SurfaceAssets>,
        );
        self.register_builtin_comp::<MeshSource>(
            world,
            "MeshSource",
            default_bytes_of::<MeshSource>,
        );
        self.register_builtin_comp::<LightParams>(
            world,
            "LightParams",
            default_bytes_of::<LightParams>,
        );
        self.register_builtin_comp::<CameraParams>(
            world,
            "CameraParams",
            default_bytes_of::<CameraParams>,
        );
        self.entity_name_handle = self.register_builtin_comp::<EntityName>(
            world,
            "EntityName",
            default_bytes_of::<EntityName>,
        );
        let despawn_h = self.register_builtin_comp::<KalpaDespawnOnExit>(
            world,
            "KalpaDespawnOnExit",
            zero_despawn_on_exit,
        );
        self.by_name.insert(
            (HandleKind::Component, "DespawnOnExit".to_owned()),
            despawn_h,
        );

        let child_of_h =
            self.register_builtin_comp::<bevy::prelude::ChildOf>(world, "ChildOf", zero_child_of);
        self.child_of_handle = child_of_h;
        self.by_name
            .insert((HandleKind::Relation, "ChildOf".to_owned()), child_of_h);

        self.register_builtin_res::<FrameTime>(world, "FrameTime");
        self.register_builtin_res::<InputSnapshot>(world, "InputSnapshot");
        self.register_builtin_res::<TransformLayoutRes>(world, "TransformLayout");

        self.app_exit_handle = self.alloc_entry(RegisteredEntry {
            handle: HandleId::INVALID,
            name: "AppExit".to_owned(),
            kind: HandleKind::Message,
            schema_hash: 0,
            size: 1,
            align: 1,
            storage_type: StorageType::Table,
            comp_flags: COMP_FLAG_MESSAGE,
            comp_id: None,
            default_bytes: vec![0],
            fields: Vec::new(),
            required_comps: Vec::new(),
            builtin_default_fn: None,
        });
    }

    fn register_builtin_comp<T: bevy::prelude::Component>(
        &mut self,
        world: &mut World,
        name: &str,
        default_fn: fn() -> Vec<u8>,
    ) -> HandleId {
        let comp_id = world.register_component::<T>();
        let storage_type = world
            .components()
            .get_info(comp_id)
            .map_or(StorageType::Table, |info| info.storage_type());
        self.alloc_entry(RegisteredEntry {
            handle: HandleId::INVALID,
            name: name.to_owned(),
            kind: HandleKind::Component,
            schema_hash: 0,
            size: size_of::<T>(),
            align: align_of::<T>().max(1),
            storage_type,
            comp_flags: if storage_type == StorageType::SparseSet {
                COMP_FLAG_SPARSE
            } else {
                0
            },
            comp_id: Some(comp_id),
            default_bytes: Vec::new(),
            fields: Vec::new(),
            required_comps: Vec::new(),
            builtin_default_fn: Some(default_fn),
        })
    }

    fn register_builtin_res<T: Resource + Default>(
        &mut self,
        world: &mut World,
        name: &str,
    ) -> HandleId {
        let comp_id = world.init_resource::<T>();
        self.alloc_entry(RegisteredEntry {
            handle: HandleId::INVALID,
            name: name.to_owned(),
            kind: HandleKind::Resource,
            schema_hash: 0,
            size: size_of::<T>(),
            align: align_of::<T>().max(1),
            storage_type: StorageType::Table,
            comp_flags: COMP_FLAG_RESOURCE,
            comp_id: Some(comp_id),
            default_bytes: Vec::new(),
            fields: Vec::new(),
            required_comps: Vec::new(),
            builtin_default_fn: None,
        })
    }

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

    pub(crate) fn get(&self, handle: HandleId) -> Option<&RegisteredEntry> {
        let idx = handle.0.checked_sub(1)? as usize;
        self.entries.get(idx)
    }

    pub(crate) fn get_mut(&mut self, handle: HandleId) -> Option<&mut RegisteredEntry> {
        let idx = handle.0.checked_sub(1)? as usize;
        self.entries.get_mut(idx)
    }

    pub(crate) fn resolve(
        &self,
        kind: HandleKind,
        name: &str,
        expected_hash: u64,
    ) -> Result<HandleId, KalpaResult> {
        let Some(&handle) = self.by_name.get(&(kind, name.to_owned())) else {
            return Err(KalpaResult::ERR_NOT_FOUND);
        };
        let Some(entry) = self.get(handle) else {
            return Err(KalpaResult::ERR_NOT_FOUND);
        };
        if expected_hash != 0 && entry.schema_hash != 0 && entry.schema_hash != expected_hash {
            return Err(KalpaResult::ERR_SCHEMA_MISMATCH);
        }
        Ok(handle)
    }

    pub(crate) fn lookup_by_name(&self, kind: HandleKind, name: &str) -> Option<HandleId> {
        self.by_name.get(&(kind, name.to_owned())).copied()
    }

    pub(crate) fn register_or_reuse_state(&mut self, name: &str) -> HandleId {
        if let Some(h) = self.lookup_by_name(HandleKind::State, name) {
            return h;
        }
        self.alloc_entry(RegisteredEntry {
            handle: HandleId::INVALID,
            name: name.to_owned(),
            kind: HandleKind::State,
            schema_hash: 0,
            size: size_of::<u32>(),
            align: align_of::<u32>(),
            storage_type: StorageType::Table,
            comp_flags: COMP_FLAG_STATE,
            comp_id: None,
            default_bytes: vec![0; size_of::<u32>()],
            fields: Vec::new(),
            required_comps: Vec::new(),
            builtin_default_fn: None,
        })
    }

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
            self.alloc_entry(RegisteredEntry {
                handle: HandleId::INVALID,
                name: name.to_owned(),
                kind: HandleKind::ExportedFn,
                schema_hash: sig_hash,
                size: 0,
                align: 1,
                storage_type: StorageType::Table,
                comp_flags: 0,
                comp_id: None,
                default_bytes: Vec::new(),
                fields: Vec::new(),
                required_comps: Vec::new(),
                builtin_default_fn: None,
            })
        };
        if self.exported_fns.len() <= handle.0 as usize {
            self.exported_fns.resize(handle.0 as usize + 1, None);
        }
        self.exported_fns[handle.0 as usize] = Some(func);
        handle
    }

    pub(crate) fn clear_exported_fn(&mut self, handle: HandleId) {
        if let Some(slot) = self.exported_fns.get_mut(handle.0 as usize) {
            *slot = None;
        }
    }

    pub(crate) fn refresh_exported_snapshot(&mut self) {
        self.exported_snapshot = Arc::new(self.exported_fns.clone());
    }

    pub(crate) fn get_handle_for_comp_id(&self, comp_id: ComponentId) -> Option<HandleId> {
        self.by_comp_id.get(&comp_id).copied()
    }

    pub(crate) fn exported_snapshot(&self) -> Arc<Vec<Option<ExportedEntryFn>>> {
        Arc::clone(&self.exported_snapshot)
    }

    /// Validates a slice of `ComponentDesc` entries before mutating world state, returning any schema error.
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
            let kind = classify_comp_kind(desc.flags);
            if kind == HandleKind::Relation && (size != 8 || align != 8) {
                return Err((KalpaResult::ERR_INVALID_ARG, name.to_owned()));
            }
            if (kind == HandleKind::Component || kind == HandleKind::Relation)
                && let Some(existing) = self.lookup_by_name(kind, name)
                && let Some(entry) = self.get(existing)
                && (entry.schema_hash != desc.schema_hash
                    || entry.size != size
                    || entry.align != align
                    || entry.comp_flags != desc.flags)
            {
                return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name.to_owned()));
            }
            if desc.field_count > 0 && desc.fields.is_null() {
                return Err((KalpaResult::ERR_NULL_PTR, name.to_owned()));
            }
            if desc.required_count > 0 && desc.required_comps.is_null() {
                return Err((KalpaResult::ERR_NULL_PTR, name.to_owned()));
            }
        }
        Ok(())
    }

    /// Commits validated `ComponentDesc` declarations and resolves intra-module `required_comps`.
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
            let default_bytes = read_default_bytes(desc, size);
            let kind = classify_comp_kind(desc.flags);

            let handle = match kind {
                HandleKind::Resource => self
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
                HandleKind::Component => {
                    if let Some(existing) = self.lookup_by_name(HandleKind::Component, &name) {
                        if let Some(entry) = self.get_mut(existing) {
                            entry.default_bytes = default_bytes;
                            entry.fields = fields;
                        }
                        existing
                    } else {
                        let storage_type = if (desc.flags & COMP_FLAG_SPARSE) != 0 {
                            StorageType::SparseSet
                        } else {
                            StorageType::Table
                        };
                        let summary_tick = storage_type == StorageType::Table;
                        let layout = Layout::from_size_align(size, align)
                            .map_err(|_| (KalpaResult::ERR_INVALID_ARG, name.clone()))?;
                        // SAFETY: Kratu/DLL POD components have no destructor (`drop = None`), are Send+Sync,
                        // and `layout` size is verified to be a multiple of `align`.
                        let descriptor = unsafe {
                            ComponentDescriptor::new_with_layout(
                                name.clone(),
                                storage_type,
                                layout,
                                None,
                                true,
                                summary_tick,
                                ComponentCloneBehavior::Default,
                                None,
                            )
                        };
                        let comp_id = world.register_component_with_descriptor(descriptor);
                        self.alloc_entry(RegisteredEntry {
                            handle: HandleId::INVALID,
                            name,
                            kind: HandleKind::Component,
                            schema_hash: desc.schema_hash,
                            size,
                            align,
                            storage_type,
                            comp_flags: desc.flags,
                            comp_id: Some(comp_id),
                            default_bytes,
                            fields,
                            required_comps: Vec::new(),
                            builtin_default_fn: None,
                        })
                    }
                }
                HandleKind::Relation => {
                    if let Some(existing) = self.lookup_by_name(HandleKind::Relation, &name) {
                        if let Some(entry) = self.get(existing)
                            && (entry.schema_hash != desc.schema_hash
                                || entry.size != size
                                || entry.align != align)
                        {
                            return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name));
                        }
                        existing
                    } else {
                        let layout = Layout::from_size_align(8, 8)
                            .map_err(|_| (KalpaResult::ERR_INVALID_ARG, name.clone()))?;
                        // SAFETY: Relation storage holds an 8 B `EntityBits` POD value (`drop = None`), Send+Sync,
                        // and `layout` is verified 8 B / align 8.
                        let descriptor = unsafe {
                            ComponentDescriptor::new_with_layout(
                                name.clone(),
                                StorageType::Table,
                                layout,
                                None,
                                true,
                                true,
                                ComponentCloneBehavior::Default,
                                None,
                            )
                        };
                        let comp_id = world.register_component_with_descriptor(descriptor);
                        self.alloc_entry(RegisteredEntry {
                            handle: HandleId::INVALID,
                            name,
                            kind: HandleKind::Relation,
                            schema_hash: desc.schema_hash,
                            size: 8,
                            align: 8,
                            storage_type: StorageType::Table,
                            comp_flags: desc.flags,
                            comp_id: Some(comp_id),
                            default_bytes,
                            fields,
                            required_comps: Vec::new(),
                            builtin_default_fn: None,
                        })
                    }
                }
                HandleKind::Event | HandleKind::Message => {
                    if let Some(existing) = self.lookup_by_name(kind, &name) {
                        if let Some(entry) = self.get(existing)
                            && (entry.schema_hash != desc.schema_hash
                                || entry.size != size
                                || entry.align != align)
                        {
                            return Err((KalpaResult::ERR_SCHEMA_MISMATCH, name));
                        }
                        existing
                    } else {
                        self.alloc_entry(RegisteredEntry {
                            handle: HandleId::INVALID,
                            name,
                            kind,
                            schema_hash: desc.schema_hash,
                            size,
                            align,
                            storage_type: StorageType::Table,
                            comp_flags: desc.flags,
                            comp_id: None,
                            default_bytes,
                            fields,
                            required_comps: Vec::new(),
                            builtin_default_fn: None,
                        })
                    }
                }
                HandleKind::State => self.register_or_reuse_state(&name),
                HandleKind::ExportedFn => unreachable_kind_guard(&name)?,
            };
            local_handles.push(handle);
        }

        // Second pass: resolve `required_comps` including `LOCAL_COMP_HANDLE_BIT`.
        for (i, desc) in descs.iter().enumerate() {
            if desc.required_count == 0 {
                continue;
            }
            // SAFETY: Validated non-null when `required_count > 0`; caller guarantees `ModuleDesc` slice validity.
            let raw_reqs = unsafe {
                core::slice::from_raw_parts(desc.required_comps, desc.required_count as usize)
            };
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

        // Verify acyclic transitive closure for newly registered required components.
        for &h in &local_handles {
            if self.expand_required_closure(h).is_err() {
                return Err((KalpaResult::ERR_INVALID_ARG, String::new()));
            }
        }

        Ok(local_handles)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_or_migrate_resource(
        &mut self,
        world: &mut World,
        name: &str,
        schema_hash: u64,
        size: usize,
        align: usize,
        default_bytes: Vec<u8>,
        fields: Vec<RegisteredField>,
    ) -> Result<HandleId, KalpaResult> {
        if let Some(existing) = self.lookup_by_name(HandleKind::Resource, name) {
            let old = self
                .get(existing)
                .ok_or(KalpaResult::ERR_NOT_FOUND)?
                .clone();
            let old_comp_id = old.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if old.schema_hash == schema_hash && old.size == size && old.align == align {
                // Unchanged schema: reuse existing resource entity without overwriting live state.
                if let Some(entry) = self.get_mut(existing) {
                    entry.default_bytes = default_bytes;
                    entry.fields = fields;
                }
                return Ok(existing);
            }

            // Schema changed on `resource` singleton: perform field-wise POD migration over `default_bytes`.
            let old_live_bytes = read_live_resource_bytes(world, old_comp_id, old.size);
            let mut migrated = default_bytes.clone();
            if let Some(old_buf) = old_live_bytes.as_deref() {
                migrate_pod_fields(&old.fields, old_buf, &fields, &mut migrated);
            }

            if old.size == size && old.align == align {
                if old_live_bytes.is_some() {
                    write_live_resource_bytes(world, old_comp_id, &migrated);
                }
            } else {
                let new_comp_id = register_dynamic_resource_comp(world, name, size, align)?;
                let had_live = world.remove_resource_by_id(old_comp_id);
                if had_live {
                    insert_dynamic_resource_bytes(world, new_comp_id, &migrated, align)?;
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

        let comp_id = register_dynamic_resource_comp(world, name, size, align)?;
        // Initialize POD resource immediately from `default_bytes` so systems can read it right away.
        insert_dynamic_resource_bytes(world, comp_id, &default_bytes, align)?;
        Ok(self.alloc_entry(RegisteredEntry {
            handle: HandleId::INVALID,
            name: name.to_owned(),
            kind: HandleKind::Resource,
            schema_hash,
            size,
            align,
            storage_type: StorageType::Table,
            comp_flags: COMP_FLAG_RESOURCE,
            comp_id: Some(comp_id),
            default_bytes,
            fields,
            required_comps: Vec::new(),
            builtin_default_fn: None,
        }))
    }

    /// Expands transitive `required_comps` for `root` in dependency-safe order (detecting cycles).
    pub(crate) fn expand_required_closure(
        &self,
        root: HandleId,
    ) -> Result<Vec<HandleId>, KalpaResult> {
        let mut out = Vec::new();
        let mut visiting = HashSet::new();
        let mut visited = HashSet::new();
        self.visit_required(root, &mut visiting, &mut visited, &mut out)?;
        Ok(out)
    }

    fn visit_required(
        &self,
        cur: HandleId,
        visiting: &mut HashSet<HandleId>,
        visited: &mut HashSet<HandleId>,
        out: &mut Vec<HandleId>,
    ) -> Result<(), KalpaResult> {
        let Some(entry) = self.get(cur) else {
            return Err(KalpaResult::ERR_NOT_FOUND);
        };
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

    /// Produces initialized default POD bytes for `handle` (either `ComponentDesc.default_bytes` or built-in default).
    pub(crate) fn default_bytes_for(&self, handle: HandleId) -> Option<Vec<u8>> {
        let entry = self.get(handle)?;
        if let Some(f) = entry.builtin_default_fn {
            return Some(f());
        }
        if !entry.default_bytes.is_empty() {
            return Some(entry.default_bytes.clone());
        }
        Some(vec![0u8; entry.size])
    }
}

fn unreachable_kind_guard(name: &str) -> Result<HandleId, (KalpaResult, String)> {
    Err((KalpaResult::ERR_INVALID_ARG, name.to_owned()))
}

/// Copies matching `(name, type_hash, size)` fields from `old_buf` into `new_buf`.
pub(crate) fn migrate_pod_fields(
    old_fields: &[RegisteredField],
    old_buf: &[u8],
    new_fields: &[RegisteredField],
    new_buf: &mut [u8],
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

fn register_dynamic_resource_comp(
    world: &mut World,
    name: &str,
    size: usize,
    align: usize,
) -> Result<ComponentId, KalpaResult> {
    let layout = Layout::from_size_align(size, align).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
    // SAFETY: POD resource has no Drop (`None`), is Send+Sync, and `layout` size is a multiple of `align`.
    let descriptor = unsafe {
        ComponentDescriptor::new_with_layout(
            name.to_owned(),
            StorageType::Table,
            layout,
            None,
            true,
            true,
            ComponentCloneBehavior::Default,
            None,
        )
    };
    Ok(world.register_component_with_descriptor(descriptor))
}

pub(crate) fn insert_dynamic_resource_bytes(
    world: &mut World,
    comp_id: ComponentId,
    bytes: &[u8],
    align: usize,
) -> Result<(), KalpaResult> {
    let existing = world.resource_entities().get(comp_id);
    let entity = existing.unwrap_or_else(|| world.spawn_empty().id());
    let is_res_id = world.register_component::<IsResource>();
    let mut aligned = AlignedPodBuf::from_slice(bytes, align)?;
    let mut em = world
        .get_entity_mut(entity)
        .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
    let ptr = aligned.owning_ptr();
    if existing.is_some() {
        // SAFETY: `ptr` owns `bytes.len()` bytes matching `comp_id`'s layout.
        unsafe {
            em.insert_by_ids(&[comp_id], core::iter::once(ptr));
        }
    } else {
        let mut is_res = core::mem::ManuallyDrop::new(IsResource::new(comp_id));
        let is_res_ptr = NonNull::from(&mut *is_res).cast::<u8>();
        // SAFETY: `is_res_ptr` owns a valid `IsResource` and `ptr` owns `bytes.len()` bytes matching `comp_id`'s layout.
        unsafe {
            em.insert_by_ids(
                &[is_res_id, comp_id],
                [OwningPtr::new(is_res_ptr), ptr].into_iter(),
            );
        }
    }
    Ok(())
}

fn read_live_resource_bytes(world: &World, comp_id: ComponentId, size: usize) -> Option<Vec<u8>> {
    let ptr = world.get_resource_by_id(comp_id)?;
    let mut out = vec![0u8; size];
    if size > 0 {
        // SAFETY: `ptr` points to `size` readable bytes for the live resource `comp_id`.
        unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), out.as_mut_ptr(), size) };
    }
    Some(out)
}

pub(crate) fn write_live_resource_bytes(world: &mut World, comp_id: ComponentId, bytes: &[u8]) {
    if let Some(mut res_mut) = world.get_resource_mut_by_id(comp_id) {
        let dst = res_mut.as_mut().as_ptr();
        if !bytes.is_empty() {
            // SAFETY: `dst` points to `bytes.len()` writable bytes for `comp_id` and does not overlap `bytes`.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        }
    }
}

/// Properly aligned owned byte buffer for passing dynamic POD components via `OwningPtr`.
pub(crate) struct AlignedPodBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedPodBuf {
    pub(crate) fn from_slice(bytes: &[u8], align: usize) -> Result<Self, KalpaResult> {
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
        // SAFETY: `size > 0` and `align` is a non-zero power of two.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        };
        // SAFETY: `bytes` is readable for `size` bytes and `ptr` is freshly allocated for `size` bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.as_ptr(), size) };
        Ok(Self { ptr, layout })
    }

    pub(crate) fn owning_ptr(&mut self) -> OwningPtr<'_> {
        // SAFETY: `self.ptr` is aligned and valid for `self.layout.size()` bytes for `'self`.
        unsafe { OwningPtr::new(self.ptr) }
    }
}

impl Drop for AlignedPodBuf {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: `self.ptr` was allocated with `self.layout` in `from_slice`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

fn default_bytes_of<T: Default>() -> Vec<u8> {
    let val = core::mem::ManuallyDrop::new(T::default());
    let size = size_of::<T>();
    let mut out = vec![0u8; size];
    if size > 0 {
        let src = (&*val as *const T).cast::<u8>();
        // SAFETY: Reading `size` raw bytes from `ManuallyDrop<T>` into `out` (`T` is a POD/Copy type).
        unsafe { ptr::copy_nonoverlapping(src, out.as_mut_ptr(), size) };
    }
    out
}

fn zero_despawn_on_exit() -> Vec<u8> {
    vec![0u8; size_of::<KalpaDespawnOnExit>()]
}

fn zero_child_of() -> Vec<u8> {
    vec![0u8; size_of::<bevy::prelude::ChildOf>()]
}

fn classify_comp_kind(flags: u32) -> HandleKind {
    if (flags & COMP_FLAG_RESOURCE) != 0 {
        HandleKind::Resource
    } else if (flags & (COMP_FLAG_GLOBAL_EVENT | COMP_FLAG_ENTITY_EVENT)) != 0 {
        HandleKind::Event
    } else if (flags & COMP_FLAG_MESSAGE) != 0 {
        HandleKind::Message
    } else if (flags & COMP_FLAG_RELATION) != 0 {
        HandleKind::Relation
    } else if (flags & COMP_FLAG_STATE) != 0 {
        HandleKind::State
    } else {
        HandleKind::Component
    }
}

fn read_fields(desc: &ComponentDesc) -> Result<Vec<RegisteredField>, (KalpaResult, String)> {
    if desc.field_count == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: Caller checked `desc.fields` is non-null; `ModuleDesc` guarantees valid `field_count` slice.
    let raw = unsafe { core::slice::from_raw_parts(desc.fields, desc.field_count as usize) };
    let mut out = Vec::with_capacity(raw.len());
    for f in raw {
        let fname = str_from_view(f.name)
            .map_err(|_| (KalpaResult::ERR_INVALID_ARG, String::new()))?
            .to_owned();
        out.push(RegisteredField {
            name: fname,
            type_hash: f.type_hash,
            offset: f.offset,
            size: f.size,
        });
    }
    Ok(out)
}

fn read_default_bytes(desc: &ComponentDesc, size: usize) -> Vec<u8> {
    if size == 0 || desc.default_bytes.is_null() {
        return vec![0u8; size];
    }
    let mut uninit: Vec<MaybeUninit<u8>> = vec![MaybeUninit::uninit(); size];
    // SAFETY: `desc.default_bytes` is non-null and valid for `size` bytes per `ComponentDesc` contract.
    unsafe {
        ptr::copy_nonoverlapping(desc.default_bytes, uninit.as_mut_ptr().cast::<u8>(), size);
        // SAFETY: All `size` bytes were just initialized by `copy_nonoverlapping`.
        core::slice::from_raw_parts(uninit.as_ptr().cast::<u8>(), size).to_vec()
    }
}

/// Converts a C-ABI `StrView` to `&str` without assuming non-null on `len == 0`.
pub(crate) fn str_from_view<'a>(view: StrView) -> Result<&'a str, KalpaResult> {
    if view.len == 0 {
        return Ok("");
    }
    if view.ptr.is_null() {
        return Err(KalpaResult::ERR_NULL_PTR);
    }
    // SAFETY: `view.ptr` is non-null and caller guarantees `view.len` readable bytes for `'a`.
    let bytes = unsafe { core::slice::from_raw_parts(view.ptr, view.len) };
    core::str::from_utf8(bytes).map_err(|_| KalpaResult::ERR_INVALID_ARG)
}

/// Contiguous double-buffered POD message queue (`buf_a` / `buf_b`) with persistent per-reader cursors.
#[derive(Debug)]
pub(crate) struct MessageChannel {
    pub(crate) elem_size: usize,
    pub(crate) start_a: usize,
    pub(crate) buf_a: Vec<u8>,
    pub(crate) start_b: usize,
    pub(crate) buf_b: Vec<u8>,
    pub(crate) total_count: usize,
}

impl MessageChannel {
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

    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<(), KalpaResult> {
        if bytes.len() != self.elem_size {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        self.buf_b.extend_from_slice(bytes);
        self.total_count = self.total_count.saturating_add(1);
        Ok(())
    }

    pub(crate) fn swap_buffers(&mut self) {
        core::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.start_a = self.start_b;
        self.buf_b.clear();
        self.start_b = self.total_count;
    }

    /// Returns `(slice_a, slice_b, next_cursor)` clamped to safe `isize::MAX / elem_size` chunks.
    pub(crate) fn unread_slices(&mut self, cursor: usize) -> (&mut [u8], &mut [u8], usize) {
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

        let clamped_cursor = cursor.max(self.start_a).min(self.total_count);
        let a_skip = clamped_cursor.saturating_sub(self.start_a).min(len_a);
        let a_avail = len_a.saturating_sub(a_skip).min(max_elems);
        let b_skip = clamped_cursor.saturating_sub(self.start_b).min(len_b);
        let b_avail = len_b.saturating_sub(b_skip).min(max_elems);

        let slice_a = if self.elem_size == 0 || a_avail == 0 {
            &mut [][..]
        } else {
            let start = a_skip * self.elem_size;
            let end = start + a_avail * self.elem_size;
            &mut self.buf_a[start..end]
        };
        let slice_b = if self.elem_size == 0 || b_avail == 0 {
            &mut [][..]
        } else {
            let start = b_skip * self.elem_size;
            let end = start + b_avail * self.elem_size;
            &mut self.buf_b[start..end]
        };
        let next_cursor = clamped_cursor
            .saturating_add(a_avail)
            .saturating_add(b_avail);
        (slice_a, slice_b, next_cursor)
    }

    pub(crate) fn unread_zst_counts(&self, cursor: usize) -> (usize, usize, usize) {
        let len_a = self.start_b.saturating_sub(self.start_a);
        let len_b = self.total_count.saturating_sub(self.start_b);
        let clamped_cursor = cursor.max(self.start_a).min(self.total_count);
        let a_avail = len_a.saturating_sub(clamped_cursor.saturating_sub(self.start_a));
        let b_avail = len_b.saturating_sub(clamped_cursor.saturating_sub(self.start_b));
        (
            a_avail,
            b_avail,
            clamped_cursor
                .saturating_add(a_avail)
                .saturating_add(b_avail),
        )
    }
}

/// Persistent cursor key `(module_name, system_name, msg_schema_hash)`.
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
    cursors: HashMap<MessageCursorKey, usize>,
}

impl DynamicMessageQueues {
    pub(crate) fn ensure_channel(&mut self, handle: HandleId, elem_size: usize, _schema_hash: u64) {
        self.channels
            .entry(handle)
            .or_insert_with(|| MessageChannel::new(elem_size));
    }

    pub(crate) fn push(
        &mut self,
        handle: HandleId,
        elem_size: usize,
        schema_hash: u64,
        bytes: &[u8],
    ) -> Result<(), KalpaResult> {
        self.ensure_channel(handle, elem_size, schema_hash);
        let Some(ch) = self.channels.get_mut(&handle) else {
            return Err(KalpaResult::ERR_NOT_FOUND);
        };
        ch.push(bytes)
    }

    pub(crate) fn cursor(&self, key: &MessageCursorKey) -> usize {
        self.cursors.get(key).copied().unwrap_or(0)
    }

    pub(crate) fn set_cursor(&mut self, key: MessageCursorKey, next: usize) {
        self.cursors.insert(key, next);
    }

    pub(crate) fn channel_mut(&mut self, handle: HandleId) -> Option<&mut MessageChannel> {
        self.channels.get_mut(&handle)
    }

    pub(crate) fn swap_all(&mut self) {
        for ch in self.channels.values_mut() {
            ch.swap_buffers();
        }
    }
}

/// Host resource storing directed entity relation edges `(source, rel, target)`.
#[derive(Resource, Default, Debug)]
pub(crate) struct RelationEdges {
    edges: HashSet<(Entity, HandleId, Entity)>,
}

impl RelationEdges {
    pub(crate) fn add(&mut self, source: Entity, rel: HandleId, target: Entity) {
        self.edges.insert((source, rel, target));
    }

    pub(crate) fn remove(&mut self, source: Entity, rel: HandleId, target: Entity) {
        self.edges.remove(&(source, rel, target));
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, source: Entity, rel: HandleId, target: Entity) -> bool {
        self.edges.contains(&(source, rel, target))
    }
}
