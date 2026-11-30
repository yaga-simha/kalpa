#![forbid(unsafe_code)]
//! `Entity` tab: `O(archetypes)` picker, `bevy_picking`, RGB triad, and retained POD Inspector.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use bevy::camera::primitives::Aabb;
use bevy::feathers::{
    controls::{
        ColorInputValue, FeathersCheckbox, FeathersColorInput, FeathersListRow,
        FeathersNumberInput, FeathersSelect, FeathersTextInput, HardLimit, NumberInputPrecision,
        NumberInputStep, NumberInputValue, OptionIndex, SoftLimit, color_input_self_update,
        list_rows_from_strings,
    },
    rounded_corners::RoundedCorners,
    tokens,
};
use bevy::input::keyboard::{KeyCode, KeyboardInput};
use bevy::input_focus::{FocusLost, FocusedInput, InputFocus};
use bevy::picking::events::PointerClick;
use bevy::picking::hover::Hovered;
use bevy::picking::pointer::PointerButton;
use bevy::prelude::*;
use bevy::scene::bsn;
use bevy::text::{EditableText, TextEdit};
use bevy::ui::Checked;
use bevy::ui_widgets::{
    Activate, Button as UiWidgetButton, SetSelected, ValueChange, checkbox_self_update,
};
use kalpa_abi::{
    FIELD_TYPE_ARRAY, FIELD_TYPE_BOOL, FIELD_TYPE_ENTITY, FIELD_TYPE_ENUM, FIELD_TYPE_F32,
    FIELD_TYPE_F64, FIELD_TYPE_I8, FIELD_TYPE_I16, FIELD_TYPE_I32, FIELD_TYPE_I64,
    FIELD_TYPE_INLINE_STR, FIELD_TYPE_MAT4, FIELD_TYPE_OPTION, FIELD_TYPE_QUAT, FIELD_TYPE_STRUCT,
    FIELD_TYPE_U8, FIELD_TYPE_U16, FIELD_TYPE_U32, FIELD_TYPE_U64, FIELD_TYPE_VEC2,
    FIELD_TYPE_VEC3, FIELD_TYPE_VEC4, HandleId, InlineStr,
};
use kalpa_runtime::{
    CameraParams, EntityName, KalpaFieldMeta, KalpaInspectorExt, KalpaRegistryRevision,
    KalpaTypeMeta, LightParams, MeshSource, ShaderUniforms, SimTransport, SurfaceAssets,
    SurfaceParams,
};

use crate::overlay::{
    VedActiveTabTracker, VedDrawerBody, VedEntityFilterClearBtn, VedEntityFilterInput, VedUiNode,
    show_toast, ved_font,
};
use crate::{VedState, VedTab, VedTelemetry, copy_to_clipboard, open_in_external_editor_in, theme};

const PICKER_ROW_CAP: usize = 100;
const NAMED_COLLECT_CAP: usize = 1000;
const ASSET_SCAN_CAP: usize = 256;
const OPTION_ENTITY_HASH: u64 = fnv1a_64(b"Option<Entity>");

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3_u64);
        i += 1;
    }
    hash
}

/// Caches continuous Euler angles (`YXZ` degrees) for `Transform::rotation` so inspector
/// scrubbing stays smooth past `±90°` pitch without gimbal-flip jumps.
#[derive(Resource, Default, Debug)]
pub struct InspectorEulerCache {
    entity: Option<Entity>,
    last_quat: Quat,
    euler_deg: [f32; 3],
}

impl InspectorEulerCache {
    /// Returns cached continuous `YXZ` Euler degrees for `entity`, resyncing from `quat` when the
    /// target entity changed or the quaternion diverged outside cache tolerance.
    pub fn ensure_for(&mut self, entity: Entity, quat: Quat) -> [f32; 3] {
        if self.entity != Some(entity) || !self.last_quat.abs_diff_eq(quat, 1e-4) {
            self.sync_from_quat(entity, quat);
        }
        self.euler_deg
    }

    /// Resynchronizes cached Euler degrees from `quat` for `entity`.
    pub fn sync_from_quat(&mut self, entity: Entity, quat: Quat) {
        let (y, x, z) = quat.to_euler(EulerRot::YXZ);
        self.entity = Some(entity);
        self.last_quat = quat;
        self.euler_deg = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
    }

    /// Reconstructs a `YXZ` rotation [`Quat`] from the cached Euler degree values.
    pub fn to_quat(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.euler_deg[1].to_radians(),
            self.euler_deg[0].to_radians(),
            self.euler_deg[2].to_radians(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssetSlot {
    VertShader,
    FragShader,
    Tex(usize),
    MeshPath,
}

impl AssetSlot {
    fn index(self) -> usize {
        match self {
            Self::VertShader => 0,
            Self::FragShader => 1,
            Self::Tex(i) => 2 + i,
            Self::MeshPath => 6,
        }
    }
}

/// Tracks the exact inputs that produced the currently mounted `Entity` tab UI tree.
#[derive(Resource, Default)]
struct EntityTabBuildCache {
    selected: Option<Entity>,
    picker_revision: u64,
    entity_filter: String,
    expanded_groups: HashSet<usize>,
    registry_rev: u64,
    selected_archetype: Option<usize>,
    mesh_kind: Option<u8>,
    expanded_shader_rows: [bool; 8],
    shader_rows_entity: Option<Entity>,
    open_asset_picker: Option<(Entity, AssetSlot)>,
    cached_asset_files: Vec<String>,
    global_tf_expanded: bool,
    force_rebuild: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PodTarget {
    TransformPos(usize),
    TransformRotDeg(usize),
    TransformScale(usize),
    EntityNameStr,
    SurfaceBaseColor,
    SurfaceEmissive,
    SurfaceMetallic,
    SurfaceRoughness,
    SurfaceUnlit,
    SurfaceAlphaMode,
    SurfaceCullMode,
    SurfaceShaderDefs,
    SurfaceAssetPath(usize),
    ShaderUniform(usize, usize),
    MeshKind,
    MeshDim(usize),
    MeshPath,
    LightKind,
    LightColor,
    LightIntensity,
    LightRange,
    LightShadows,
    CameraClearColor,
    CameraFov,
    CameraNear,
    CameraFar,
    CameraActive,
    GenericField {
        handle: HandleId,
        offset: u32,
        size: u32,
        type_tag: u32,
        sub_idx: u8,
    },
    GenericOptionEntityToggle {
        handle: HandleId,
        offset: u32,
        size: u32,
    },
}

#[derive(Component, Clone, Copy)]
struct InspectorBinding {
    entity: Entity,
    target: PodTarget,
}

#[derive(Component)]
struct SelectIndexCache(usize);

#[derive(Component)]
struct CompLiveCard {
    entity: Entity,
    handle: HandleId,
    last_tick: u32,
    pulse_rem: f32,
}

#[derive(Component)]
struct CompLiveDot(Entity);

#[derive(Component)]
struct EntityChipLabel {
    entity: Entity,
    handle: HandleId,
    offset: u32,
    btn_entity: Entity,
}

#[derive(Component)]
struct EntityChipTarget(Option<Entity>);

#[derive(Component)]
struct GlobalTfSummaryText(Entity);

#[derive(Component)]
struct VedPickerContainer;

#[derive(Component)]
struct VedInspectorContainer;

#[derive(Component)]
struct VedPickerRowEntity(Entity);

#[derive(Resource)]
struct EntityTabQueries {
    drawer_body: QueryState<Entity, With<VedDrawerBody>>,
    children_q: QueryState<Option<&'static Children>>,
    picker_q: QueryState<Entity, With<VedPickerContainer>>,
    inspector_q: QueryState<Entity, With<VedInspectorContainer>>,
    picker_rows_q: QueryState<(&'static VedPickerRowEntity, &'static mut BackgroundColor)>,
    cards_q: QueryState<(Entity, &'static CompLiveCard)>,
    dots_q: QueryState<(Entity, &'static CompLiveDot)>,
    bindings_q: QueryState<(Entity, &'static InspectorBinding)>,
    gt_q: QueryState<(Entity, &'static GlobalTfSummaryText)>,
    chip_q: QueryState<(Entity, &'static EntityChipLabel)>,
}

impl FromWorld for EntityTabQueries {
    fn from_world(world: &mut World) -> Self {
        Self {
            drawer_body: world.query_filtered(),
            children_q: world.query(),
            picker_q: world.query_filtered(),
            inspector_q: world.query_filtered(),
            picker_rows_q: world.query(),
            cards_q: world.query(),
            dots_q: world.query(),
            bindings_q: world.query(),
            gt_q: world.query(),
            chip_q: world.query(),
        }
    }
}

#[derive(Resource, Default)]
struct EntityTabScratch {
    sync_widgets: Vec<(Entity, InspectorBinding)>,
    pod_cache: HashMap<u32, (bool, Vec<u8>)>,
    gt_updates: Vec<(Entity, String)>,
    chip_updates: Vec<(Entity, Entity, Option<Entity>, String, Color)>,
    chip_labels: HashMap<Entity, String>,
    scratch_str: String,
    pulse_cards: Vec<(Entity, Entity, HandleId, u32, f32)>,
    pulse_buf: Vec<u8>,
    active_pulses: HashMap<Entity, f32>,
    pulse_dots: Vec<(Entity, Entity)>,
    has_active_pulse: bool,
}

fn ved_entity_tab_open(state: Res<VedState>) -> bool {
    state.open && state.active_tab == VedTab::Entity
}

fn ved_inspector_sync_needed(state: Res<VedState>) -> bool {
    (state.open && state.active_tab == VedTab::Entity) || state.active_drag_widget.is_some()
}

fn ved_has_selected(state: Res<VedState>) -> bool {
    state.selected.is_some()
}

pub(crate) fn register(app: &mut App) {
    app.init_resource::<InspectorEulerCache>()
        .init_resource::<EntityTabBuildCache>()
        .init_resource::<EntityTabQueries>()
        .init_resource::<EntityTabScratch>()
        .add_observer(on_pointer_click_select)
        .add_systems(
            Update,
            (
                ved_sync_filter_input.run_if(ved_entity_tab_open),
                ved_rebuild_entity_tab_if_needed.run_if(ved_entity_tab_open),
                ved_sync_inspector_values.run_if(ved_inspector_sync_needed),
            )
                .chain(),
        )
        .add_systems(
            PostUpdate,
            ved_draw_selection_triad.run_if(ved_has_selected),
        );
}

// ============================================================================
// 1. 3D Click-to-Select (`bevy_picking`) & Non-Interactive Bounds / Triad
// ============================================================================

type UiOrCamFilter = Or<(With<VedUiNode>, With<Node>, With<Camera>)>;
type SelectedTriadItem<'a> = (
    &'a GlobalTransform,
    Option<&'a Aabb>,
    Option<&'a MeshSource>,
);

fn on_pointer_click_select(
    ev: On<PointerClick>,
    ui_q: Query<(), UiOrCamFilter>,
    parents: Query<&ChildOf>,
    mut commands: Commands,
) {
    if ev.button != PointerButton::Primary {
        return;
    }
    let target = ev.event_target();
    if ui_q.contains(target) || parents.iter_ancestors(target).any(|a| ui_q.contains(a)) {
        return;
    }

    commands.queue(move |world: &mut World| {
        let mut curr = Some(target);
        let mut chosen = None;
        let mut handles = Vec::new();
        while let Some(e) = curr {
            if world.get::<VedUiNode>(e).is_some() || world.get::<Node>(e).is_some() {
                return;
            }
            world.entity_kalpa_handles_into(e, &mut handles);
            if !handles.is_empty() {
                chosen = Some(e);
                break;
            }
            curr = world.get::<ChildOf>(e).map(ChildOf::parent);
        }

        let Some(selected_ent) = chosen else {
            return;
        };
        let unnamed_arch_idx = if world.get::<EntityName>(selected_ent).is_none() {
            world
                .get_entity(selected_ent)
                .ok()
                .map(|er| er.archetype().id().index())
        } else {
            None
        };

        if let Some(mut state) = world.get_resource_mut::<VedState>() {
            state.selected = Some(selected_ent);
            if let Some(arch_idx) = unnamed_arch_idx {
                state.expanded_groups.insert(arch_idx);
            }
        }
    });
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_draw_selection_triad(
    state: Res<VedState>,
    mut gizmos: Gizmos,
    q_selected: Query<SelectedTriadItem<'_>>,
) {
    let Some(selected) = state.selected else {
        return;
    };
    let Ok((global_tf, aabb, mesh_source)) = q_selected.get(selected) else {
        return;
    };

    let (box_center, box_size) = if let Some(aabb) = aabb {
        (
            Vec3::from(aabb.center),
            (Vec3::from(aabb.half_extents) * 2.0).max(Vec3::splat(0.05)),
        )
    } else if let Some(ms) = mesh_source {
        let size = match ms.kind {
            0 => Vec3::new(ms.dims[0], ms.dims[1], ms.dims[2]),
            1 => Vec3::splat(ms.dims[0] * 2.0),
            2 => Vec3::new(ms.dims[0], 0.05, ms.dims[2]),
            3 => Vec3::new(ms.dims[0] * 2.0, ms.dims[1], ms.dims[0] * 2.0),
            _ => Vec3::ONE,
        };
        (Vec3::ZERO, size.max(Vec3::splat(0.1)))
    } else {
        (Vec3::ZERO, Vec3::splat(0.5))
    };

    let box_tf = global_tf.to_matrix()
        * Mat4::from_scale_rotation_translation(box_size, Quat::IDENTITY, box_center);
    gizmos.cube(box_tf, theme::ACCENT_ORANGE);

    let (_, rot, pos) = global_tf.to_scale_rotation_translation();
    let axis_len = aabb
        .map(|a| a.half_extents.length().clamp(0.45, 2.0))
        .unwrap_or(0.8);
    gizmos.line(pos, pos + rot * Vec3::X * axis_len, theme::AXIS_X);
    gizmos.line(pos, pos + rot * Vec3::Y * axis_len, theme::AXIS_Y);
    gizmos.line(pos, pos + rot * Vec3::Z * axis_len, theme::AXIS_Z);
}

// ============================================================================
// 2. Filter Sync & Retained Tree Rebuild (`O(archetypes)` Picker + Inspector)
// ============================================================================

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_sync_filter_input(
    mut state: ResMut<VedState>,
    mut q_filter: Query<&mut EditableText, With<VedEntityFilterInput>>,
    mut q_clear_btn: Query<&mut Node, With<VedEntityFilterClearBtn>>,
) {
    for mut editable in &mut q_filter {
        if editable.is_changed() && editable.value() != state.entity_filter.as_str() {
            state.entity_filter.clear();
            let _ = write!(&mut state.entity_filter, "{}", editable.value());
        } else if state.is_changed() && editable.value() != state.entity_filter.as_str() {
            set_editable_text_if_changed(&mut editable, &state.entity_filter);
        }
    }
    let clear_display = if state.entity_filter.is_empty() {
        Display::None
    } else {
        Display::Flex
    };
    for mut node in &mut q_clear_btn {
        if node.display != clear_display {
            node.display = clear_display;
        }
    }
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_rebuild_entity_tab_if_needed(world: &mut World) {
    let Some((open, active_tab, selected, picker_rev)) = world
        .get_resource::<VedState>()
        .map(|s| (s.open, s.active_tab, s.selected, s.picker_revision))
    else {
        return;
    };
    if !open || active_tab != VedTab::Entity {
        return;
    }

    let reg_rev = world
        .get_resource::<KalpaRegistryRevision>()
        .map_or(0, |r| r.0);
    let mounted_tab = world
        .get_resource::<VedActiveTabTracker>()
        .and_then(|t| t.mounted_tab);

    let sel_arch = selected.and_then(|e| {
        world
            .get_entity(e)
            .ok()
            .map(|er| er.archetype().id().index())
    });
    let mesh_kind = selected.and_then(|e| world.get::<MeshSource>(e).map(|m| m.kind));

    let (needs_tab_mount, needs_picker_rebuild, needs_inspector_rebuild, selected_changed) = {
        let Some(state) = world.get_resource::<VedState>() else {
            return;
        };
        let Some(cache) = world.get_resource::<EntityTabBuildCache>() else {
            return;
        };
        let tab_mount = mounted_tab != Some(VedTab::Entity);
        let sel_diff = cache.selected != selected;
        let picker_diff = cache.picker_revision != picker_rev
            || cache.entity_filter != state.entity_filter
            || cache.expanded_groups != state.expanded_groups
            || cache.registry_rev != reg_rev;
        let inspector_diff = cache.force_rebuild
            || sel_diff
            || cache.registry_rev != reg_rev
            || cache.selected_archetype != sel_arch
            || cache.mesh_kind != mesh_kind;
        (tab_mount, picker_diff, inspector_diff, sel_diff)
    };

    if !needs_tab_mount && !needs_picker_rebuild && !needs_inspector_rebuild {
        return;
    }

    let Some(body) = find_drawer_body(world) else {
        return;
    };

    // Clone only when a rebuild is actually triggered!
    let (filter, expanded) = {
        let Some(state) = world.get_resource::<VedState>() else {
            return;
        };
        (state.entity_filter.clone(), state.expanded_groups.clone())
    };

    let expanded_shader_rows = if needs_tab_mount || needs_inspector_rebuild {
        init_or_get_shader_rows(world, selected)
    } else {
        world
            .get_resource::<EntityTabBuildCache>()
            .map_or([false; 8], |c| c.expanded_shader_rows)
    };

    let open_picker = {
        let Some(mut cache) = world.get_resource_mut::<EntityTabBuildCache>() else {
            return;
        };
        cache.selected = selected;
        cache.picker_revision = picker_rev;
        if cache.entity_filter != filter {
            cache.entity_filter.clone_from(&filter);
        }
        cache.expanded_groups = expanded.clone();
        cache.registry_rev = reg_rev;
        cache.selected_archetype = sel_arch;
        cache.mesh_kind = mesh_kind;
        cache.force_rebuild = false;
        if cache
            .open_asset_picker
            .is_some_and(|(e, _)| Some(e) != selected)
        {
            cache.open_asset_picker = None;
        }
        cache.open_asset_picker
    };
    let cached_files = if needs_tab_mount || needs_inspector_rebuild {
        world
            .get_resource::<EntityTabBuildCache>()
            .map(|c| c.cached_asset_files.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let global_tf_expanded = world
        .get_resource::<EntityTabBuildCache>()
        .is_some_and(|c| c.global_tf_expanded);

    if needs_tab_mount {
        world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
            let children: Vec<Entity> = qs
                .children_q
                .get(world, body)
                .ok()
                .flatten()
                .map(|c| c.iter().collect())
                .unwrap_or_default();
            let mut commands = world.commands();
            for child in children {
                commands.entity(child).despawn();
            }
        });
        world.flush();

        if let Some(mut tracker) = world.get_resource_mut::<VedActiveTabTracker>() {
            tracker.mounted_tab = Some(VedTab::Entity);
        }

        let picker_data = collect_picker_data(world, &filter, &expanded);
        let selected_info = collect_selected_components(world, selected);

        let mut commands = world.commands();
        let picker_cont = commands
            .spawn((
                ChildOf(body),
                VedPickerContainer,
                Node {
                    width: percent(100),
                    flex_direction: FlexDirection::Column,
                    ..Default::default()
                },
            ))
            .id();
        build_picker_list(&mut commands, picker_cont, selected, &picker_data);

        let insp_cont = commands
            .spawn((
                ChildOf(body),
                VedInspectorContainer,
                Node {
                    width: percent(100),
                    flex_direction: FlexDirection::Column,
                    row_gap: px(6),
                    ..Default::default()
                },
            ))
            .id();
        build_inspector_section(
            &mut commands,
            insp_cont,
            selected,
            &selected_info,
            &expanded_shader_rows,
            open_picker,
            &cached_files,
            global_tf_expanded,
        );
        world.flush();
        return;
    }

    if needs_picker_rebuild {
        let picker_cont = world
            .resource_scope::<EntityTabQueries, _>(|world, mut qs| qs.picker_q.iter(world).next());
        if let Some(cont_ent) = picker_cont {
            let picker_data = collect_picker_data(world, &filter, &expanded);
            world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
                let children: Vec<Entity> = qs
                    .children_q
                    .get(world, cont_ent)
                    .ok()
                    .flatten()
                    .map(|c| c.iter().collect())
                    .unwrap_or_default();
                let mut commands = world.commands();
                for child in children {
                    commands.entity(child).despawn();
                }
                build_picker_list(&mut commands, cont_ent, selected, &picker_data);
            });
            world.flush();
        }
    } else if selected_changed {
        world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
            for (row_ent, mut bg) in qs.picker_rows_q.iter_mut(world) {
                let target = if selected == Some(row_ent.0) {
                    theme::ACCENT_BLUE
                } else {
                    Color::NONE
                };
                if bg.0 != target {
                    bg.0 = target;
                }
            }
        });
    }

    if needs_inspector_rebuild {
        let insp_cont = world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
            qs.inspector_q.iter(world).next()
        });
        if let Some(cont_ent) = insp_cont {
            let selected_info = collect_selected_components(world, selected);
            world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
                let children: Vec<Entity> = qs
                    .children_q
                    .get(world, cont_ent)
                    .ok()
                    .flatten()
                    .map(|c| c.iter().collect())
                    .unwrap_or_default();
                let mut commands = world.commands();
                for child in children {
                    commands.entity(child).despawn();
                }
                build_inspector_section(
                    &mut commands,
                    cont_ent,
                    selected,
                    &selected_info,
                    &expanded_shader_rows,
                    open_picker,
                    &cached_files,
                    global_tf_expanded,
                );
            });
            world.flush();
        }
    }
}

fn find_drawer_body(world: &mut World) -> Option<Entity> {
    world.resource_scope::<EntityTabQueries, _>(|world, mut qs| qs.drawer_body.iter(world).next())
}

fn init_or_get_shader_rows(world: &mut World, selected: Option<Entity>) -> [bool; 8] {
    let already_for_entity = world
        .get_resource::<EntityTabBuildCache>()
        .is_some_and(|c| c.shader_rows_entity == selected);
    if already_for_entity && let Some(c) = world.get_resource::<EntityTabBuildCache>() {
        return c.expanded_shader_rows;
    }

    let mut rows = [false; 8];
    if let Some(e) = selected
        && let Some(u) = world.get::<ShaderUniforms>(e)
    {
        for (i, row) in u.params.iter().enumerate() {
            if row.iter().any(|&v| v != 0.0) {
                rows[i] = true;
            }
        }
    }
    if let Some(mut c) = world.get_resource_mut::<EntityTabBuildCache>() {
        c.shader_rows_entity = selected;
        c.expanded_shader_rows = rows;
    }
    rows
}

// ============================================================================
// 3. `O(archetypes)` Picker Data Collection
// ============================================================================

struct NamedPickerEntry {
    entity: Entity,
    name: String,
    parent: Option<Entity>,
    primary: String,
}

struct UnnamedGroup {
    arch_idx: usize,
    label: String,
    count: usize,
    sample_entities: Vec<Entity>,
}

struct PickerData {
    named_rows: Vec<(NamedPickerEntry, usize)>,
    unnamed_groups: Vec<UnnamedGroup>,
    omitted_count: usize,
}

fn build_meta_lookup(types: &[KalpaTypeMeta]) -> HashMap<u32, usize> {
    let mut map = HashMap::with_capacity(types.len());
    for (idx, meta) in types.iter().enumerate() {
        map.insert(meta.handle.0, idx);
    }
    map
}

fn primary_comp_label(
    handles: &[HandleId],
    types: &[KalpaTypeMeta],
    lookup: &HashMap<u32, usize>,
) -> String {
    let is_core = |name: &str| {
        matches!(
            name,
            "Transform" | "GlobalTransform" | "ChildOf" | "EntityName" | "KalpaDespawnOnExit"
        )
    };
    if let Some(tag) = handles.iter().find_map(|h| {
        let meta = types.get(*lookup.get(&h.0)?)?;
        (meta.is_tag && !is_core(&meta.name)).then(|| meta.name.clone())
    }) {
        return tag;
    }
    if let Some(comp) = handles.iter().find_map(|h| {
        let meta = types.get(*lookup.get(&h.0)?)?;
        (!is_core(&meta.name)).then(|| meta.name.clone())
    }) {
        return comp;
    }
    handles
        .first()
        .and_then(|h| lookup.get(&h.0).and_then(|&i| types.get(i)))
        .map_or_else(|| "Entity".to_owned(), |m| m.name.clone())
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let nb = needle.as_bytes();
    haystack
        .as_bytes()
        .windows(nb.len())
        .any(|w| w.eq_ignore_ascii_case(nb))
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn collect_picker_data(
    world: &World,
    filter: &str,
    expanded_groups: &HashSet<usize>,
) -> PickerData {
    let filter_trimmed = filter.trim();
    let types = world.kalpa_types();
    let lookup = build_meta_lookup(types);
    let entity_name_cid = world.components().get_id(TypeId::of::<EntityName>());

    let mut arch_handles = Vec::new();
    let mut named_entries: Vec<NamedPickerEntry> = Vec::new();
    let mut unnamed_groups: Vec<UnnamedGroup> = Vec::new();
    let mut omitted_count = 0usize;

    for arch in world.archetypes().iter() {
        if arch.is_empty() {
            continue;
        }
        world.kalpa_archetype_handles_into(arch, &mut arch_handles);
        if arch_handles.is_empty() {
            continue;
        }

        let arch_matches_filter = filter_trimmed.is_empty()
            || arch_handles.iter().any(|h| {
                lookup
                    .get(&h.0)
                    .and_then(|&idx| types.get(idx))
                    .is_some_and(|m| contains_ascii_ci(&m.name, filter_trimmed))
            });
        let has_name = entity_name_cid.is_some_and(|cid| arch.contains(cid));

        if !has_name && !arch_matches_filter {
            continue;
        }

        let primary = primary_comp_label(&arch_handles, types, &lookup);

        if has_name {
            for ae in arch.entities() {
                let ent = ae.id();
                let name_str = world.get::<EntityName>(ent).map_or("", |n| n.0.as_str());
                if arch_matches_filter || contains_ascii_ci(name_str, filter_trimmed) {
                    if named_entries.len() < NAMED_COLLECT_CAP {
                        let parent = world.get::<ChildOf>(ent).map(ChildOf::parent);
                        named_entries.push(NamedPickerEntry {
                            entity: ent,
                            name: name_str.to_owned(),
                            parent,
                            primary: primary.clone(),
                        });
                    } else {
                        omitted_count += 1;
                    }
                }
            }
        } else {
            let arch_idx = arch.id().index();
            let count = arch.len() as usize;
            let sample_entities = if count == 1 || expanded_groups.contains(&arch_idx) {
                arch.entities()
                    .iter()
                    .take(PICKER_ROW_CAP)
                    .map(|ae| ae.id())
                    .collect()
            } else {
                Vec::new()
            };
            unnamed_groups.push(UnnamedGroup {
                arch_idx,
                label: primary,
                count,
                sample_entities,
            });
        }
    }

    // Order named entries hierarchically by `ChildOf` where parent is also in `named_entries`.
    named_entries.sort_by(|a, b| a.name.cmp(&b.name).then(a.entity.cmp(&b.entity)));
    let named_rows =
        if named_entries.len() <= 1 || !named_entries.iter().any(|e| e.parent.is_some()) {
            if named_entries.len() > PICKER_ROW_CAP {
                omitted_count += named_entries.len() - PICKER_ROW_CAP;
                named_entries.truncate(PICKER_ROW_CAP);
            }
            named_entries.into_iter().map(|e| (e, 0)).collect()
        } else {
            let named_set: HashSet<Entity> = named_entries.iter().map(|e| e.entity).collect();
            let mut children_map: HashMap<Entity, Vec<usize>> = HashMap::new();
            let mut roots: Vec<usize> = Vec::new();
            for (idx, entry) in named_entries.iter().enumerate() {
                if let Some(p) = entry.parent
                    && named_set.contains(&p)
                {
                    children_map.entry(p).or_default().push(idx);
                } else {
                    roots.push(idx);
                }
            }

            let mut ordered: Vec<(Option<NamedPickerEntry>, usize)> =
                Vec::with_capacity(named_entries.len());
            let mut slots: Vec<Option<NamedPickerEntry>> =
                named_entries.into_iter().map(Some).collect();
            let mut stack: Vec<(usize, usize)> = roots.into_iter().rev().map(|i| (i, 0)).collect();
            while let Some((idx, depth)) = stack.pop() {
                if let Some(entry) = slots.get_mut(idx).and_then(Option::take) {
                    let ent = entry.entity;
                    ordered.push((Some(entry), depth.min(4)));
                    if let Some(kids) = children_map.get(&ent) {
                        for &kid_idx in kids.iter().rev() {
                            stack.push((kid_idx, depth + 1));
                        }
                    }
                }
            }

            let mut rows = Vec::with_capacity(ordered.len().min(PICKER_ROW_CAP));
            for (opt_entry, depth) in ordered {
                if let Some(entry) = opt_entry {
                    if rows.len() < PICKER_ROW_CAP {
                        rows.push((entry, depth));
                    } else {
                        omitted_count += 1;
                    }
                }
            }
            rows
        };

    PickerData {
        named_rows,
        unnamed_groups,
        omitted_count,
    }
}

// ============================================================================
// 4. Selected Component Snapshot Collection
// ============================================================================

struct SelectedComponentSnap {
    meta: KalpaTypeMeta,
    bytes: Vec<u8>,
    changed_tick: u32,
}

struct SelectedInspectorSnap {
    transform: Option<Transform>,
    global_transform: Option<GlobalTransform>,
    entity_name: Option<String>,
    surface_params: Option<SurfaceParams>,
    surface_assets: Option<SurfaceAssets>,
    shader_uniforms: Option<ShaderUniforms>,
    mesh_source: Option<MeshSource>,
    light_params: Option<LightParams>,
    camera_params: Option<CameraParams>,
    euler_deg: [f32; 3],
    components: Vec<SelectedComponentSnap>,
    entity_labels: HashMap<Entity, String>,
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn collect_selected_components(
    world: &mut World,
    selected: Option<Entity>,
) -> Option<SelectedInspectorSnap> {
    let entity = selected?;
    if world.get_entity(entity).is_err() {
        return None;
    }

    let transform = world.get::<Transform>(entity).copied();
    let global_transform = world.get::<GlobalTransform>(entity).copied();
    let entity_name = world
        .get::<EntityName>(entity)
        .map(|n| n.0.as_str().to_owned());
    let surface_params = world.get::<SurfaceParams>(entity).copied();
    let surface_assets = world.get::<SurfaceAssets>(entity).copied();
    let shader_uniforms = world.get::<ShaderUniforms>(entity).copied();
    let mesh_source = world.get::<MeshSource>(entity).copied();
    let light_params = world.get::<LightParams>(entity).copied();
    let camera_params = world.get::<CameraParams>(entity).copied();

    let euler_deg = if let Some(tf) = transform
        && let Some(mut cache) = world.get_resource_mut::<InspectorEulerCache>()
    {
        cache.ensure_for(entity, tf.rotation)
    } else {
        [0.0; 3]
    };

    let mut handles = Vec::new();
    world.entity_kalpa_handles_into(entity, &mut handles);
    let types = world.kalpa_types().to_vec();
    let lookup = build_meta_lookup(&types);

    let mut components = Vec::new();
    let mut referenced_entities = Vec::new();
    for h in handles {
        let Some(&idx) = lookup.get(&h.0) else {
            continue;
        };
        let Some(meta) = types.get(idx) else {
            continue;
        };
        if meta.name == "ChildOf" {
            continue;
        }
        let mut bytes = Vec::new();
        let tick = world
            .read_pod_component_into(entity, h, &mut bytes)
            .unwrap_or(0);
        for f in &meta.fields {
            if (f.type_tag == FIELD_TYPE_ENTITY || is_option_entity_field(f))
                && let Some(bits) = read_u64(&bytes, f.offset as usize)
                && bits != 0
                && let Some(e) = Entity::try_from_bits(bits)
            {
                referenced_entities.push(e);
            }
        }
        components.push(SelectedComponentSnap {
            meta: meta.clone(),
            bytes,
            changed_tick: tick,
        });
    }

    let mut entity_labels = HashMap::new();
    for e in referenced_entities {
        if let Some(en) = world.get::<EntityName>(e) {
            entity_labels.insert(e, en.0.as_str().to_owned());
        }
    }

    Some(SelectedInspectorSnap {
        transform,
        global_transform,
        entity_name,
        surface_params,
        surface_assets,
        shader_uniforms,
        mesh_source,
        light_params,
        camera_params,
        euler_deg,
        components,
        entity_labels,
    })
}

// ============================================================================
// 5. Retained UI Tree Builders
// ============================================================================

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn build_picker_list(
    commands: &mut Commands,
    body: Entity,
    selected: Option<Entity>,
    data: &PickerData,
) {
    let container = commands
        .spawn((
            ChildOf(body),
            Node {
                width: percent(100),
                max_height: px(210),
                flex_direction: FlexDirection::Column,
                overflow: Overflow::scroll_y(),
                row_gap: px(2),
                padding: UiRect::all(px(4)),
                border_radius: BorderRadius::all(px(4)),
                border: UiRect::all(px(1)),
                ..Default::default()
            },
            ScrollPosition::default(),
            BackgroundColor(theme::BG_SURFACE),
            BorderColor::all(theme::BORDER),
        ))
        .id();

    let mut rows_emitted = 0usize;
    let mut omitted = data.omitted_count;

    for (entry, depth) in &data.named_rows {
        if rows_emitted >= PICKER_ROW_CAP {
            omitted += 1;
            continue;
        }
        rows_emitted += 1;
        let prefix = if *depth > 0 { "└ " } else { "" };
        let display_name = if entry.name.is_empty() {
            format!("{} ({})", entry.primary, entry.entity)
        } else {
            entry.name.clone()
        };
        let label = format!("{prefix}{display_name}");
        spawn_picker_entity_row(
            commands,
            container,
            entry.entity,
            &label,
            (*depth as f32) * 10.0,
            selected == Some(entry.entity),
        );
    }

    for group in &data.unnamed_groups {
        if rows_emitted >= PICKER_ROW_CAP {
            omitted += group.count;
            continue;
        }
        if group.count == 1
            && let Some(&ent) = group.sample_entities.first()
        {
            rows_emitted += 1;
            let label = format!("{} (#{})", group.label, ent.index());
            spawn_picker_entity_row(commands, container, ent, &label, 0.0, selected == Some(ent));
            continue;
        }

        rows_emitted += 1;
        let expanded = !group.sample_entities.is_empty();
        let glyph = if expanded { "▾" } else { "▸" };
        let group_label = format!("{glyph} {} (×{})", group.label, group.count);
        let arch_idx = group.arch_idx;
        commands
            .spawn((
                ChildOf(container),
                UiWidgetButton,
                Node {
                    width: percent(100),
                    padding: UiRect::axes(px(6), px(3)),
                    border_radius: BorderRadius::all(px(3)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new(group_label),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(move |_ev: On<Activate>, mut state: ResMut<VedState>| {
                if !state.expanded_groups.remove(&arch_idx) {
                    state.expanded_groups.insert(arch_idx);
                }
            });

        if expanded {
            let mut shown_kids = 0usize;
            for &ent in &group.sample_entities {
                if rows_emitted >= PICKER_ROW_CAP {
                    break;
                }
                rows_emitted += 1;
                shown_kids += 1;
                let kid_label = format!("└ {} #{}", group.label, ent.index());
                spawn_picker_entity_row(
                    commands,
                    container,
                    ent,
                    &kid_label,
                    10.0,
                    selected == Some(ent),
                );
            }
            if group.count > shown_kids {
                omitted += group.count - shown_kids;
            }
        }
    }

    if rows_emitted == 0 {
        commands.spawn((
            ChildOf(container),
            Text::new("No matching entities"),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        ));
    }

    if omitted > 0 {
        commands.spawn((
            ChildOf(container),
            Text::new(format!("+ {omitted} more — filter to narrow")),
            ved_font(10.5),
            TextColor(theme::TEXT_MUTED),
        ));
    }
}

fn spawn_picker_entity_row(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    label: &str,
    indent_px: f32,
    is_selected: bool,
) {
    commands
        .spawn((
            ChildOf(parent),
            UiWidgetButton,
            VedPickerRowEntity(entity),
            Node {
                width: percent(100),
                padding: UiRect {
                    left: px(6.0 + indent_px),
                    right: px(6.0),
                    top: px(3.0),
                    bottom: px(3.0),
                },
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(if is_selected {
                theme::ACCENT_BLUE
            } else {
                Color::NONE
            }),
            Hovered::default(),
            children![(
                Text::new(label),
                ved_font(11.5),
                TextColor(theme::TEXT_PRIMARY),
            )],
        ))
        .observe(move |_ev: On<Activate>, mut state: ResMut<VedState>| {
            state.selected = Some(entity);
        });
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn build_inspector_section(
    commands: &mut Commands,
    body: Entity,
    selected: Option<Entity>,
    snap: &Option<SelectedInspectorSnap>,
    expanded_shader_rows: &[bool; 8],
    open_picker: Option<(Entity, AssetSlot)>,
    cached_files: &[String],
    global_tf_expanded: bool,
) {
    let Some(entity) = selected else {
        commands.spawn((
            ChildOf(body),
            Text::new("Click a 3D mesh or pick an entity above."),
            ved_font(11.5),
            TextColor(theme::TEXT_MUTED),
        ));
        return;
    };
    let Some(snap) = snap else {
        commands.spawn((
            ChildOf(body),
            Text::new(format!("Entity {entity} despawned.")),
            ved_font(11.5),
            TextColor(theme::TEXT_MUTED),
        ));
        return;
    };

    let title = match &snap.entity_name {
        Some(n) if !n.is_empty() => format!("{n} ({entity})"),
        _ => format!("Entity {entity}"),
    };
    commands.spawn((
        ChildOf(body),
        Text::new(title),
        ved_font(12.0),
        TextColor(theme::ACCENT_ORANGE),
    ));

    for comp in &snap.components {
        let card_body = spawn_component_card(commands, body, entity, comp);
        match comp.meta.name.as_str() {
            "Transform" => {
                if let Some(tf) = snap.transform {
                    build_transform_ui(commands, card_body, entity, tf, snap.euler_deg);
                }
            }
            "GlobalTransform" => {
                if let Some(gt) = snap.global_transform {
                    build_global_transform_ui(commands, card_body, entity, gt, global_tf_expanded);
                }
            }
            "EntityName" => {
                let name_str = snap.entity_name.as_deref().unwrap_or("");
                spawn_text_row(
                    commands,
                    card_body,
                    "name",
                    name_str,
                    64,
                    InspectorBinding {
                        entity,
                        target: PodTarget::EntityNameStr,
                    },
                );
            }
            "SurfaceParams" => {
                if let Some(sp) = snap.surface_params {
                    build_surface_params_ui(commands, card_body, entity, sp);
                }
            }
            "SurfaceAssets" => {
                if let Some(sa) = snap.surface_assets {
                    build_surface_assets_ui(
                        commands,
                        card_body,
                        entity,
                        sa,
                        open_picker,
                        cached_files,
                    );
                }
            }
            "ShaderUniforms" => {
                if let Some(su) = snap.shader_uniforms {
                    build_shader_uniforms_ui(commands, card_body, entity, su, expanded_shader_rows);
                }
            }
            "MeshSource" => {
                if let Some(ms) = snap.mesh_source {
                    build_mesh_source_ui(
                        commands,
                        card_body,
                        entity,
                        ms,
                        open_picker,
                        cached_files,
                    );
                }
            }
            "LightParams" => {
                if let Some(lp) = snap.light_params {
                    build_light_params_ui(commands, card_body, entity, lp);
                }
            }
            "CameraParams" => {
                if let Some(cp) = snap.camera_params {
                    build_camera_params_ui(commands, card_body, entity, cp);
                }
            }
            _ => {
                build_generic_pod_ui(
                    commands,
                    card_body,
                    entity,
                    &comp.meta,
                    &comp.bytes,
                    &snap.entity_labels,
                );
            }
        }
    }
}

fn spawn_component_card(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    comp: &SelectedComponentSnap,
) -> Entity {
    let card = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                padding: UiRect::all(px(6)),
                border_radius: BorderRadius::all(px(5)),
                border: UiRect::all(px(1)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_SURFACE),
            BorderColor::all(theme::BORDER),
            CompLiveCard {
                entity,
                handle: comp.meta.handle,
                last_tick: comp.changed_tick,
                pulse_rem: 0.0,
            },
        ))
        .id();

    let header = commands
        .spawn((
            ChildOf(card),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                column_gap: px(4),
                ..Default::default()
            },
        ))
        .id();

    let left = commands
        .spawn((
            ChildOf(header),
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(5),
                ..Default::default()
            },
        ))
        .id();

    commands.spawn((
        ChildOf(left),
        Text::new(&comp.meta.name),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));

    commands.spawn((
        ChildOf(left),
        CompLiveDot(card),
        Text::new("● Live"),
        ved_font(10.0),
        TextColor(theme::TEXT_MUTED),
    ));

    let handle = comp.meta.handle;
    let comp_name = comp.meta.name.clone();
    commands
        .spawn((
            ChildOf(header),
            UiWidgetButton,
            Node {
                padding: UiRect::axes(px(5), px(2)),
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            Hovered::default(),
            children![(
                Text::new("Copy .kratu"),
                ved_font(10.0),
                TextColor(theme::TEXT_MUTED),
            )],
        ))
        .observe(move |_ev: On<Activate>, mut commands: Commands| {
            let comp_name = comp_name.clone();
            commands.queue(move |world: &mut World| {
                let snippet = format_component_as_kratu(world, entity, handle, &comp_name);
                let ok = copy_to_clipboard(&snippet);
                if let Some(mut state) = world.get_resource_mut::<VedState>() {
                    if ok {
                        show_toast(&mut state, format!("Copied {comp_name} as .kratu"));
                    } else {
                        state.clipboard_fallback = Some(snippet);
                        show_toast(&mut state, "Clipboard unavailable — see modal");
                    }
                }
            });
        });

    card
}

// ============================================================================
// 6. Curated Built-In Component UIs
// ============================================================================

fn build_transform_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    tf: Transform,
    euler_deg: [f32; 3],
) {
    spawn_vec3_row(
        commands,
        parent,
        "pos",
        tf.translation.to_array(),
        3,
        0.1,
        [
            InspectorBinding {
                entity,
                target: PodTarget::TransformPos(0),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformPos(1),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformPos(2),
            },
        ],
    );
    spawn_vec3_row(
        commands,
        parent,
        "rot°",
        euler_deg,
        1,
        1.0,
        [
            InspectorBinding {
                entity,
                target: PodTarget::TransformRotDeg(0),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformRotDeg(1),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformRotDeg(2),
            },
        ],
    );
    spawn_vec3_row(
        commands,
        parent,
        "scale",
        tf.scale.to_array(),
        3,
        0.05,
        [
            InspectorBinding {
                entity,
                target: PodTarget::TransformScale(0),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformScale(1),
            },
            InspectorBinding {
                entity,
                target: PodTarget::TransformScale(2),
            },
        ],
    );
}

fn build_global_transform_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    gt: GlobalTransform,
    expanded: bool,
) {
    let (scale, rot, pos) = gt.to_scale_rotation_translation();
    let glyph = if expanded { "▾" } else { "▸" };
    let header_text = format!("{glyph} world: ({:.2}, {:.2}, {:.2})", pos.x, pos.y, pos.z);
    commands
        .spawn((
            ChildOf(parent),
            UiWidgetButton,
            VedPickerRowEntity(entity),
            Node {
                width: percent(100),
                padding: UiRect::axes(px(4), px(2)),
                ..Default::default()
            },
            Hovered::default(),
            children![(
                GlobalTfSummaryText(entity),
                Text::new(header_text),
                ved_font(11.0),
                TextColor(theme::TEXT_MUTED),
            )],
        ))
        .observe(
            |_ev: On<Activate>, mut cache: ResMut<EntityTabBuildCache>| {
                cache.global_tf_expanded = !cache.global_tf_expanded;
                cache.force_rebuild = true;
            },
        );

    if expanded {
        commands.spawn((
            ChildOf(parent),
            Text::new(format!(
                "rot: ({:.3}, {:.3}, {:.3}, {:.3})\nscale: ({:.2}, {:.2}, {:.2})",
                rot.x, rot.y, rot.z, rot.w, scale.x, scale.y, scale.z
            )),
            ved_font(10.5),
            TextColor(theme::TEXT_MUTED),
        ));
    }
}

fn build_surface_params_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    sp: SurfaceParams,
) {
    spawn_color_row(
        commands,
        parent,
        "base_color",
        sp.base_color,
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceBaseColor,
        },
    );
    spawn_color_row(
        commands,
        parent,
        "emissive",
        sp.emissive,
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceEmissive,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "metallic",
        sp.metallic,
        Some((0.0, 1.0)),
        2,
        0.02,
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceMetallic,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "roughness",
        sp.roughness,
        Some((0.0, 1.0)),
        2,
        0.02,
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceRoughness,
        },
    );
    spawn_bool_row(
        commands,
        parent,
        "unlit",
        sp.unlit != 0,
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceUnlit,
        },
    );
    spawn_select_row(
        commands,
        parent,
        "alpha_mode",
        &["Opaque", "Mask(0.5)", "Blend", "Add"],
        (sp.alpha_mode as usize).min(3),
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceAlphaMode,
        },
    );
    spawn_select_row(
        commands,
        parent,
        "cull_mode",
        &["Back", "Front", "None"],
        (sp.cull_mode as usize).min(2),
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceCullMode,
        },
    );
    spawn_i64_row(
        commands,
        parent,
        "shader_defs",
        sp.shader_defs as i64,
        Some((0, u32::MAX as i64)),
        InspectorBinding {
            entity,
            target: PodTarget::SurfaceShaderDefs,
        },
    );
}

fn build_surface_assets_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    sa: SurfaceAssets,
    open_picker: Option<(Entity, AssetSlot)>,
    cached_files: &[String],
) {
    let slots = [
        (
            "vert_shader",
            AssetSlot::VertShader,
            sa.vert_shader.as_str(),
        ),
        (
            "frag_shader",
            AssetSlot::FragShader,
            sa.frag_shader.as_str(),
        ),
        ("tex[0]", AssetSlot::Tex(0), sa.tex_paths[0].as_str()),
        ("tex[1]", AssetSlot::Tex(1), sa.tex_paths[1].as_str()),
        ("tex[2]", AssetSlot::Tex(2), sa.tex_paths[2].as_str()),
        ("tex[3]", AssetSlot::Tex(3), sa.tex_paths[3].as_str()),
    ];
    for (label, slot, val) in slots {
        spawn_asset_slot_row(
            commands,
            parent,
            entity,
            label,
            slot,
            val,
            PodTarget::SurfaceAssetPath(slot.index()),
            open_picker == Some((entity, slot)),
            cached_files,
        );
    }
}

fn build_shader_uniforms_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    su: ShaderUniforms,
    expanded_rows: &[bool; 8],
) {
    for (row_idx, row_vals) in su.params.iter().enumerate() {
        let is_open = expanded_rows[row_idx];
        let glyph = if is_open { "▾" } else { "▸" };
        let summary = format!(
            "{glyph} [{row_idx}] ({:.2}, {:.2}, {:.2}, {:.2})",
            row_vals[0], row_vals[1], row_vals[2], row_vals[3]
        );
        commands
            .spawn((
                ChildOf(parent),
                UiWidgetButton,
                Node {
                    width: percent(100),
                    padding: UiRect::axes(px(4), px(2)),
                    ..Default::default()
                },
                Hovered::default(),
                children![(
                    Text::new(summary),
                    ved_font(10.5),
                    TextColor(theme::TEXT_MUTED),
                )],
            ))
            .observe(
                move |_ev: On<Activate>, mut cache: ResMut<EntityTabBuildCache>| {
                    cache.expanded_shader_rows[row_idx] = !cache.expanded_shader_rows[row_idx];
                    cache.force_rebuild = true;
                },
            );

        if is_open {
            spawn_vec4_row(
                commands,
                parent,
                &format!("p[{row_idx}]"),
                *row_vals,
                [
                    InspectorBinding {
                        entity,
                        target: PodTarget::ShaderUniform(row_idx, 0),
                    },
                    InspectorBinding {
                        entity,
                        target: PodTarget::ShaderUniform(row_idx, 1),
                    },
                    InspectorBinding {
                        entity,
                        target: PodTarget::ShaderUniform(row_idx, 2),
                    },
                    InspectorBinding {
                        entity,
                        target: PodTarget::ShaderUniform(row_idx, 3),
                    },
                ],
            );
        }
    }
}

fn build_mesh_source_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    ms: MeshSource,
    open_picker: Option<(Entity, AssetSlot)>,
    cached_files: &[String],
) {
    spawn_select_row(
        commands,
        parent,
        "kind",
        &["Cuboid", "Sphere", "Plane3d", "Cylinder", "External"],
        (ms.kind as usize).min(4),
        InspectorBinding {
            entity,
            target: PodTarget::MeshKind,
        },
    );

    match ms.kind {
        0 => {
            spawn_vec3_row(
                commands,
                parent,
                "size",
                [ms.dims[0], ms.dims[1], ms.dims[2]],
                3,
                0.1,
                [
                    InspectorBinding {
                        entity,
                        target: PodTarget::MeshDim(0),
                    },
                    InspectorBinding {
                        entity,
                        target: PodTarget::MeshDim(1),
                    },
                    InspectorBinding {
                        entity,
                        target: PodTarget::MeshDim(2),
                    },
                ],
            );
        }
        1 => {
            spawn_f32_row(
                commands,
                parent,
                "radius",
                ms.dims[0],
                Some((0.01, 10_000.0)),
                3,
                0.05,
                InspectorBinding {
                    entity,
                    target: PodTarget::MeshDim(0),
                },
            );
        }
        2 => {
            spawn_f32_row(
                commands,
                parent,
                "width_x",
                ms.dims[0],
                Some((0.01, 10_000.0)),
                2,
                0.2,
                InspectorBinding {
                    entity,
                    target: PodTarget::MeshDim(0),
                },
            );
            spawn_f32_row(
                commands,
                parent,
                "depth_z",
                ms.dims[2],
                Some((0.01, 10_000.0)),
                2,
                0.2,
                InspectorBinding {
                    entity,
                    target: PodTarget::MeshDim(2),
                },
            );
        }
        3 => {
            spawn_f32_row(
                commands,
                parent,
                "radius",
                ms.dims[0],
                Some((0.01, 10_000.0)),
                3,
                0.05,
                InspectorBinding {
                    entity,
                    target: PodTarget::MeshDim(0),
                },
            );
            spawn_f32_row(
                commands,
                parent,
                "height",
                ms.dims[1],
                Some((0.01, 10_000.0)),
                3,
                0.1,
                InspectorBinding {
                    entity,
                    target: PodTarget::MeshDim(1),
                },
            );
        }
        _ => {
            spawn_asset_slot_row(
                commands,
                parent,
                entity,
                "path",
                AssetSlot::MeshPath,
                ms.path.as_str(),
                PodTarget::MeshPath,
                open_picker == Some((entity, AssetSlot::MeshPath)),
                cached_files,
            );
        }
    }
}

fn build_light_params_ui(commands: &mut Commands, parent: Entity, entity: Entity, lp: LightParams) {
    spawn_select_row(
        commands,
        parent,
        "kind",
        &["Point", "Directional", "Spot"],
        (lp.kind as usize).min(2),
        InspectorBinding {
            entity,
            target: PodTarget::LightKind,
        },
    );
    spawn_color_row(
        commands,
        parent,
        "color",
        lp.color,
        InspectorBinding {
            entity,
            target: PodTarget::LightColor,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "intensity",
        lp.intensity,
        Some((0.0, 1_000_000.0)),
        1,
        50.0,
        InspectorBinding {
            entity,
            target: PodTarget::LightIntensity,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "range",
        lp.range,
        Some((0.0, 10_000.0)),
        2,
        0.5,
        InspectorBinding {
            entity,
            target: PodTarget::LightRange,
        },
    );
    spawn_bool_row(
        commands,
        parent,
        "shadows",
        lp.shadows_enabled != 0,
        InspectorBinding {
            entity,
            target: PodTarget::LightShadows,
        },
    );
}

fn build_camera_params_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    cp: CameraParams,
) {
    spawn_color_row(
        commands,
        parent,
        "clear_color",
        cp.clear_color,
        InspectorBinding {
            entity,
            target: PodTarget::CameraClearColor,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "fov_deg",
        cp.fov_deg,
        Some((5.0, 170.0)),
        1,
        1.0,
        InspectorBinding {
            entity,
            target: PodTarget::CameraFov,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "near",
        cp.near,
        Some((0.001, 100.0)),
        3,
        0.01,
        InspectorBinding {
            entity,
            target: PodTarget::CameraNear,
        },
    );
    spawn_f32_row(
        commands,
        parent,
        "far",
        cp.far,
        Some((1.0, 100_000.0)),
        1,
        10.0,
        InspectorBinding {
            entity,
            target: PodTarget::CameraFar,
        },
    );
    spawn_bool_row(
        commands,
        parent,
        "active",
        cp.active != 0,
        InspectorBinding {
            entity,
            target: PodTarget::CameraActive,
        },
    );
}

// ============================================================================
// 7. Generic Flat `FieldDesc` POD Inspector UI
// ============================================================================

fn is_option_entity_field(f: &KalpaFieldMeta) -> bool {
    f.type_tag == FIELD_TYPE_OPTION && f.type_hash == OPTION_ENTITY_HASH && f.size == 8
}

fn build_generic_pod_ui(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    meta: &KalpaTypeMeta,
    bytes: &[u8],
    entity_labels: &HashMap<Entity, String>,
) {
    if meta.is_tag {
        commands.spawn((
            ChildOf(parent),
            Text::new("(tag component)"),
            ved_font(10.5),
            TextColor(theme::TEXT_MUTED),
        ));
        return;
    }

    for f in &meta.fields {
        let off = f.offset as usize;
        let bind = |sub_idx: u8| InspectorBinding {
            entity,
            target: PodTarget::GenericField {
                handle: meta.handle,
                offset: f.offset,
                size: f.size,
                type_tag: f.type_tag,
                sub_idx,
            },
        };

        match f.type_tag {
            FIELD_TYPE_BOOL => {
                let val = read_u8(bytes, off).is_some_and(|b| b != 0);
                spawn_bool_row(commands, parent, &f.name, val, bind(0));
            }
            FIELD_TYPE_U8 => {
                let val = read_u8(bytes, off).unwrap_or(0) as i32;
                spawn_i32_row(commands, parent, &f.name, val, Some((0, 255)), bind(0));
            }
            FIELD_TYPE_I8 => {
                let val = read_i8(bytes, off).unwrap_or(0) as i32;
                spawn_i32_row(commands, parent, &f.name, val, Some((-128, 127)), bind(0));
            }
            FIELD_TYPE_U16 => {
                let val = read_u16(bytes, off).unwrap_or(0) as i32;
                spawn_i32_row(commands, parent, &f.name, val, Some((0, 65535)), bind(0));
            }
            FIELD_TYPE_I16 => {
                let val = read_i16(bytes, off).unwrap_or(0) as i32;
                spawn_i32_row(
                    commands,
                    parent,
                    &f.name,
                    val,
                    Some((i16::MIN as i32, i16::MAX as i32)),
                    bind(0),
                );
            }
            FIELD_TYPE_U32 => {
                let val = read_u32(bytes, off).unwrap_or(0) as i64;
                spawn_i64_row(
                    commands,
                    parent,
                    &f.name,
                    val,
                    Some((0, u32::MAX as i64)),
                    bind(0),
                );
            }
            FIELD_TYPE_I32 => {
                let val = read_i32(bytes, off).unwrap_or(0);
                spawn_i32_row(commands, parent, &f.name, val, None, bind(0));
            }
            FIELD_TYPE_U64 => {
                let val = read_u64(bytes, off).unwrap_or(0).min(i64::MAX as u64) as i64;
                spawn_i64_row(commands, parent, &f.name, val, Some((0, i64::MAX)), bind(0));
            }
            FIELD_TYPE_I64 => {
                let val = read_i64(bytes, off).unwrap_or(0);
                spawn_i64_row(commands, parent, &f.name, val, None, bind(0));
            }
            FIELD_TYPE_F32 => {
                let val = read_f32(bytes, off).unwrap_or(0.0);
                spawn_f32_row(commands, parent, &f.name, val, None, 3, 0.05, bind(0));
            }
            FIELD_TYPE_F64 => {
                let val = read_f64(bytes, off).unwrap_or(0.0);
                spawn_f64_row(commands, parent, &f.name, val, bind(0));
            }
            FIELD_TYPE_VEC2 => {
                let v = [
                    read_f32(bytes, off).unwrap_or(0.0),
                    read_f32(bytes, off + 4).unwrap_or(0.0),
                ];
                spawn_vec2_row(commands, parent, &f.name, v, [bind(0), bind(1)]);
            }
            FIELD_TYPE_VEC3 => {
                let v = [
                    read_f32(bytes, off).unwrap_or(0.0),
                    read_f32(bytes, off + 4).unwrap_or(0.0),
                    read_f32(bytes, off + 8).unwrap_or(0.0),
                ];
                spawn_vec3_row(
                    commands,
                    parent,
                    &f.name,
                    v,
                    3,
                    0.05,
                    [bind(0), bind(1), bind(2)],
                );
            }
            FIELD_TYPE_VEC4 => {
                let v = [
                    read_f32(bytes, off).unwrap_or(0.0),
                    read_f32(bytes, off + 4).unwrap_or(0.0),
                    read_f32(bytes, off + 8).unwrap_or(0.0),
                    read_f32(bytes, off + 12).unwrap_or(0.0),
                ];
                spawn_vec4_row(
                    commands,
                    parent,
                    &f.name,
                    v,
                    [bind(0), bind(1), bind(2), bind(3)],
                );
            }
            FIELD_TYPE_QUAT => {
                let q = Quat::from_xyzw(
                    read_f32(bytes, off).unwrap_or(0.0),
                    read_f32(bytes, off + 4).unwrap_or(0.0),
                    read_f32(bytes, off + 8).unwrap_or(0.0),
                    read_f32(bytes, off + 12).unwrap_or(1.0),
                );
                let (y, x, z) = q.to_euler(EulerRot::YXZ);
                spawn_vec3_row(
                    commands,
                    parent,
                    &f.name,
                    [x.to_degrees(), y.to_degrees(), z.to_degrees()],
                    1,
                    1.0,
                    [bind(0), bind(1), bind(2)],
                );
            }
            FIELD_TYPE_MAT4 => {
                commands.spawn((
                    ChildOf(parent),
                    Text::new(&f.name),
                    ved_font(11.0),
                    TextColor(theme::TEXT_MUTED),
                ));
                for r in 0..4 {
                    let row_vals = [
                        read_f32(bytes, off + r * 4).unwrap_or(0.0),
                        read_f32(bytes, off + 16 + r * 4).unwrap_or(0.0),
                        read_f32(bytes, off + 32 + r * 4).unwrap_or(0.0),
                        read_f32(bytes, off + 48 + r * 4).unwrap_or(0.0),
                    ];
                    spawn_vec4_row(
                        commands,
                        parent,
                        &format!("r{r}"),
                        row_vals,
                        [
                            bind((r) as u8),
                            bind((4 + r) as u8),
                            bind((8 + r) as u8),
                            bind((12 + r) as u8),
                        ],
                    );
                }
            }
            FIELD_TYPE_ENTITY => {
                let bits = read_u64(bytes, off).unwrap_or(0);
                let target_ent = (bits != 0).then(|| Entity::try_from_bits(bits)).flatten();
                spawn_entity_chip_row(
                    commands,
                    parent,
                    &f.name,
                    entity,
                    meta.handle,
                    f.offset,
                    f.size,
                    false,
                    target_ent,
                    entity_labels,
                );
            }
            FIELD_TYPE_INLINE_STR => {
                let s = read_inline_str(bytes, off, f.size as usize);
                let max_bytes = f.size.saturating_sub(4) as usize;
                spawn_text_row(commands, parent, &f.name, &s, max_bytes, bind(0));
            }
            FIELD_TYPE_ENUM => {
                let disc = read_u32(bytes, off).unwrap_or(0);
                if !f.enum_variants.is_empty() {
                    let labels: Vec<&str> = f.enum_variants.iter().map(String::as_str).collect();
                    let sel = (disc as usize).min(labels.len().saturating_sub(1));
                    spawn_select_row(commands, parent, &f.name, &labels, sel, bind(0));
                } else {
                    spawn_i64_row(
                        commands,
                        parent,
                        &f.name,
                        disc as i64,
                        Some((0, u32::MAX as i64)),
                        bind(0),
                    );
                }
            }
            FIELD_TYPE_OPTION if is_option_entity_field(f) => {
                let bits = read_u64(bytes, off).unwrap_or(0);
                let target_ent = (bits != 0).then(|| Entity::try_from_bits(bits)).flatten();
                spawn_entity_chip_row(
                    commands,
                    parent,
                    &f.name,
                    entity,
                    meta.handle,
                    f.offset,
                    f.size,
                    true,
                    target_ent,
                    entity_labels,
                );
            }
            FIELD_TYPE_STRUCT | FIELD_TYPE_ARRAY | FIELD_TYPE_OPTION => {
                let kind_label = match f.type_tag {
                    FIELD_TYPE_STRUCT => "Struct",
                    FIELD_TYPE_ARRAY => "Array",
                    _ => "Option",
                };
                commands.spawn((
                    ChildOf(parent),
                    Text::new(format!("{}: {kind_label} ({} B)", f.name, f.size)),
                    ved_font(11.0),
                    TextColor(theme::TEXT_MUTED),
                ));
            }
            other => {
                commands.spawn((
                    ChildOf(parent),
                    Text::new(format!("{}: tag({other}) ({} B)", f.name, f.size)),
                    ved_font(11.0),
                    TextColor(theme::TEXT_MUTED),
                ));
            }
        }
    }
}

// ============================================================================
// 8. Reusable Feathers Field Row Spawners
// ============================================================================

fn spawn_labeled_row(commands: &mut Commands, parent: Entity, label: &str) -> Entity {
    let row = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                column_gap: px(6),
                ..Default::default()
            },
        ))
        .id();
    commands.spawn((
        ChildOf(row),
        Node {
            width: px(86),
            flex_shrink: 0.0,
            ..Default::default()
        },
        children![(
            Text::new(label),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        )],
    ));
    row
}

#[allow(clippy::too_many_arguments)]
fn spawn_f32_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    val: f32,
    range: Option<(f32, f32)>,
    precision: i32,
    step: f64,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let mut ec = commands.queue_spawn_scene(bsn! { @FeathersNumberInput });
    ec.insert((
        ChildOf(row),
        Node {
            flex_grow: 1.0,
            ..Default::default()
        },
        NumberInputValue::F32(val),
        NumberInputPrecision(precision),
        NumberInputStep(step),
        binding,
    ));
    if let Some((min, max)) = range {
        ec.insert((SoftLimit::f32(min..=max), HardLimit::f32(min..=max)));
    }
    ec.observe(on_number_change_f32);
}

fn spawn_f64_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    val: f64,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    commands
        .queue_spawn_scene(bsn! { @FeathersNumberInput })
        .insert((
            ChildOf(row),
            Node {
                flex_grow: 1.0,
                ..Default::default()
            },
            NumberInputValue::F64(val),
            NumberInputPrecision(4),
            NumberInputStep(0.05),
            binding,
        ))
        .observe(on_number_change_f64);
}

fn spawn_i32_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    val: i32,
    range: Option<(i32, i32)>,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let mut ec = commands.queue_spawn_scene(bsn! { @FeathersNumberInput });
    ec.insert((
        ChildOf(row),
        Node {
            flex_grow: 1.0,
            ..Default::default()
        },
        NumberInputValue::I32(val),
        NumberInputStep(1.0),
        binding,
    ));
    if let Some((min, max)) = range {
        ec.insert(HardLimit::i32(min..=max));
    }
    ec.observe(on_number_change_i32);
}

fn spawn_i64_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    val: i64,
    range: Option<(i64, i64)>,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let mut ec = commands.queue_spawn_scene(bsn! { @FeathersNumberInput });
    ec.insert((
        ChildOf(row),
        Node {
            flex_grow: 1.0,
            ..Default::default()
        },
        NumberInputValue::I64(val),
        NumberInputStep(1.0),
        binding,
    ));
    if let Some((min, max)) = range {
        ec.insert(HardLimit::i64(min..=max));
    }
    ec.observe(on_number_change_i64);
}

fn spawn_vec2_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    vals: [f32; 2],
    bindings: [InspectorBinding; 2],
) {
    commands.spawn((
        ChildOf(parent),
        Text::new(label),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));
    let row = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                column_gap: px(3),
                ..Default::default()
            },
        ))
        .id();
    let specs = [
        ("X", tokens::TEXT_INPUT_X_AXIS, vals[0], bindings[0]),
        ("Y", tokens::TEXT_INPUT_Y_AXIS, vals[1], bindings[1]),
    ];
    for (axis, sigil, v, bind) in specs {
        commands
            .queue_spawn_scene(bsn! {
                @FeathersNumberInput {
                    @label_text: {Some(axis)},
                    @sigil_color: {sigil},
                }
            })
            .insert((
                ChildOf(row),
                Node {
                    flex_grow: 1.0,
                    flex_basis: px(0),
                    ..Default::default()
                },
                NumberInputValue::F32(v),
                NumberInputPrecision(3),
                NumberInputStep(0.05),
                bind,
            ))
            .observe(on_number_change_f32);
    }
}

fn spawn_vec3_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    vals: [f32; 3],
    precision: i32,
    step: f64,
    bindings: [InspectorBinding; 3],
) {
    commands.spawn((
        ChildOf(parent),
        Text::new(label),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));
    let row = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                column_gap: px(3),
                ..Default::default()
            },
        ))
        .id();
    let specs = [
        ("X", tokens::TEXT_INPUT_X_AXIS, vals[0], bindings[0]),
        ("Y", tokens::TEXT_INPUT_Y_AXIS, vals[1], bindings[1]),
        ("Z", tokens::TEXT_INPUT_Z_AXIS, vals[2], bindings[2]),
    ];
    for (axis, sigil, v, bind) in specs {
        commands
            .queue_spawn_scene(bsn! {
                @FeathersNumberInput {
                    @label_text: {Some(axis)},
                    @sigil_color: {sigil},
                }
            })
            .insert((
                ChildOf(row),
                Node {
                    flex_grow: 1.0,
                    flex_basis: px(0),
                    ..Default::default()
                },
                NumberInputValue::F32(v),
                NumberInputPrecision(precision),
                NumberInputStep(step),
                bind,
            ))
            .observe(on_number_change_f32);
    }
}

fn spawn_vec4_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    vals: [f32; 4],
    bindings: [InspectorBinding; 4],
) {
    commands.spawn((
        ChildOf(parent),
        Text::new(label),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));
    let row = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                column_gap: px(2),
                ..Default::default()
            },
        ))
        .id();
    let specs = [
        ("X", tokens::TEXT_INPUT_X_AXIS, vals[0], bindings[0]),
        ("Y", tokens::TEXT_INPUT_Y_AXIS, vals[1], bindings[1]),
        ("Z", tokens::TEXT_INPUT_Z_AXIS, vals[2], bindings[2]),
        ("W", tokens::TEXT_INPUT_W_AXIS, vals[3], bindings[3]),
    ];
    for (axis, sigil, v, bind) in specs {
        commands
            .queue_spawn_scene(bsn! {
                @FeathersNumberInput {
                    @label_text: {Some(axis)},
                    @sigil_color: {sigil},
                }
            })
            .insert((
                ChildOf(row),
                Node {
                    flex_grow: 1.0,
                    flex_basis: px(0),
                    ..Default::default()
                },
                NumberInputValue::F32(v),
                NumberInputPrecision(2),
                NumberInputStep(0.05),
                bind,
            ))
            .observe(on_number_change_f32);
    }
}

fn spawn_bool_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    checked: bool,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let mut ec = commands.queue_spawn_scene(bsn! { @FeathersCheckbox });
    ec.insert((ChildOf(row), binding));
    if checked {
        ec.insert(Checked);
    }
    ec.observe(checkbox_self_update).observe(on_bool_change);
}

fn spawn_color_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    rgba: [f32; 4],
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let color = Color::linear_rgba(rgba[0], rgba[1], rgba[2], rgba[3]);
    commands
        .queue_spawn_scene(bsn! { @FeathersColorInput })
        .insert((ChildOf(row), ColorInputValue(color), binding))
        .observe(color_input_self_update)
        .observe(on_color_change);
}

fn spawn_select_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    labels: &[&str],
    selected_idx: usize,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let options = list_rows_from_strings(labels.iter().copied(), Some(selected_idx));
    commands
        .queue_spawn_scene(bsn! {
            @FeathersSelect {
                @options: {options},
                @corners: RoundedCorners::All,
            }
        })
        .insert((
            ChildOf(row),
            Node {
                flex_grow: 1.0,
                ..Default::default()
            },
            SelectIndexCache(selected_idx),
            binding,
        ))
        .observe(on_select_change);
}

fn spawn_text_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    val: &str,
    max_chars: usize,
    binding: InspectorBinding,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let frame = commands
        .spawn((
            ChildOf(row),
            Node {
                flex_grow: 1.0,
                padding: UiRect::axes(px(5), px(3)),
                border_radius: BorderRadius::all(px(4)),
                border: UiRect::all(px(1)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            BorderColor::all(theme::BORDER),
        ))
        .id();
    commands
        .queue_spawn_scene(bsn! {
            @FeathersTextInput {
                @max_characters: {Some(max_chars)},
            }
        })
        .insert((ChildOf(frame), EditableText::new(val), binding))
        .observe(on_text_enter)
        .observe(on_text_focus_lost);
}

#[allow(clippy::too_many_arguments)]
fn spawn_entity_chip_row(
    commands: &mut Commands,
    parent: Entity,
    label: &str,
    entity: Entity,
    handle: HandleId,
    offset: u32,
    size: u32,
    is_option: bool,
    target: Option<Entity>,
    entity_labels: &HashMap<Entity, String>,
) {
    let row = spawn_labeled_row(commands, parent, label);
    let wrap = commands
        .spawn((
            ChildOf(row),
            Node {
                flex_grow: 1.0,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(4),
                ..Default::default()
            },
        ))
        .id();

    if is_option {
        let mut ec = commands.queue_spawn_scene(bsn! { @FeathersCheckbox });
        ec.insert((
            ChildOf(wrap),
            InspectorBinding {
                entity,
                target: PodTarget::GenericOptionEntityToggle {
                    handle,
                    offset,
                    size,
                },
            },
        ));
        if target.is_some() {
            ec.insert(Checked);
        }
        ec.observe(checkbox_self_update).observe(on_bool_change);
    }

    let chip_text = format_entity_chip(target, entity_labels);
    let btn = commands
        .spawn((
            ChildOf(wrap),
            UiWidgetButton,
            EntityChipTarget(target),
            Node {
                flex_grow: 1.0,
                padding: UiRect::axes(px(6), px(2)),
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            Hovered::default(),
        ))
        .observe(
            |ev: On<Activate>, targets: Query<&EntityChipTarget>, mut state: ResMut<VedState>| {
                if let Ok(&EntityChipTarget(Some(t))) = targets.get(ev.event_target()) {
                    state.selected = Some(t);
                }
            },
        )
        .id();
    commands.spawn((
        ChildOf(btn),
        EntityChipLabel {
            entity,
            handle,
            offset,
            btn_entity: btn,
        },
        Text::new(chip_text),
        ved_font(11.0),
        TextColor(if target.is_some() {
            theme::ACCENT_BLUE
        } else {
            theme::TEXT_MUTED
        }),
    ));
}

#[allow(clippy::too_many_arguments)]
fn spawn_asset_slot_row(
    commands: &mut Commands,
    parent: Entity,
    entity: Entity,
    label: &str,
    slot: AssetSlot,
    value: &str,
    target: PodTarget,
    picker_open: bool,
    cached_files: &[String],
) {
    commands.spawn((
        ChildOf(parent),
        Text::new(label),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));

    let row = commands
        .spawn((
            ChildOf(parent),
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(3),
                ..Default::default()
            },
        ))
        .id();

    let frame = commands
        .spawn((
            ChildOf(row),
            Node {
                flex_grow: 1.0,
                padding: UiRect::axes(px(4), px(2)),
                border_radius: BorderRadius::all(px(4)),
                border: UiRect::all(px(1)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            BorderColor::all(theme::BORDER),
        ))
        .id();
    commands
        .queue_spawn_scene(bsn! { @FeathersTextInput })
        .insert((
            ChildOf(frame),
            EditableText::new(value),
            InspectorBinding { entity, target },
        ))
        .observe(on_text_enter)
        .observe(on_text_focus_lost);

    commands
        .spawn((
            ChildOf(row),
            UiWidgetButton,
            Node {
                padding: UiRect::axes(px(5), px(3)),
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(if picker_open {
                theme::ACCENT_BLUE
            } else {
                theme::BG_FIELD
            }),
            Hovered::default(),
            children![(
                Text::new("▾"),
                ved_font(10.5),
                TextColor(theme::TEXT_PRIMARY),
            )],
        ))
        .observe(
            move |_ev: On<Activate>,
                  state: Res<VedState>,
                  mut cache: ResMut<EntityTabBuildCache>| {
                if cache.open_asset_picker == Some((entity, slot)) {
                    cache.open_asset_picker = None;
                } else {
                    cache.cached_asset_files =
                        scan_assets_for_slot(state.assets_root.as_deref(), slot);
                    cache.open_asset_picker = Some((entity, slot));
                }
                cache.force_rebuild = true;
            },
        );

    let path_str = value.to_owned();
    commands
        .spawn((
            ChildOf(row),
            UiWidgetButton,
            Node {
                padding: UiRect::axes(px(5), px(3)),
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            Hovered::default(),
            children![(
                Text::new("Open"),
                ved_font(10.5),
                TextColor(if path_str.is_empty() {
                    theme::TEXT_MUTED
                } else {
                    theme::TEXT_PRIMARY
                }),
            )],
        ))
        .observe(move |_ev: On<Activate>, mut state: ResMut<VedState>| {
            if path_str.is_empty() {
                show_toast(&mut state, "Asset path is empty");
            } else {
                open_in_external_editor_in(
                    state.external_editor.as_deref(),
                    state.assets_root.as_deref(),
                    &path_str,
                    None,
                    None,
                );
            }
        });

    if picker_open {
        let dropdown = commands
            .spawn((
                ChildOf(parent),
                Node {
                    width: percent(100),
                    max_height: px(120),
                    flex_direction: FlexDirection::Column,
                    overflow: Overflow::scroll_y(),
                    row_gap: px(2),
                    padding: UiRect::all(px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    border: UiRect::all(px(1)),
                    ..Default::default()
                },
                ScrollPosition::default(),
                BackgroundColor(theme::BG_PANEL),
                BorderColor::all(theme::ACCENT_BLUE),
            ))
            .id();

        spawn_asset_dropdown_item(commands, dropdown, entity, target, "(Clear)", "");
        if cached_files.is_empty() {
            commands.spawn((
                ChildOf(dropdown),
                Text::new("(no matching files in assets/)"),
                ved_font(10.5),
                TextColor(theme::TEXT_MUTED),
            ));
        } else {
            for candidate in cached_files {
                spawn_asset_dropdown_item(commands, dropdown, entity, target, candidate, candidate);
            }
        }
    }
}

fn spawn_asset_dropdown_item(
    commands: &mut Commands,
    dropdown: Entity,
    entity: Entity,
    target: PodTarget,
    label: &str,
    path_val: &str,
) {
    let path_owned = path_val.to_owned();
    commands
        .spawn((
            ChildOf(dropdown),
            UiWidgetButton,
            Node {
                width: percent(100),
                padding: UiRect::axes(px(5), px(2)),
                border_radius: BorderRadius::all(px(3)),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
            Hovered::default(),
            children![(
                Text::new(label),
                ved_font(10.5),
                TextColor(theme::TEXT_PRIMARY),
            )],
        ))
        .observe(move |_ev: On<Activate>, mut commands: Commands| {
            let p = path_owned.clone();
            commands.queue(move |world: &mut World| {
                apply_text_target(world, entity, target, &p);
                if let Some(mut cache) = world.get_resource_mut::<EntityTabBuildCache>() {
                    cache.open_asset_picker = None;
                    cache.force_rebuild = true;
                }
            });
        });
}

fn scan_assets_for_slot(assets_root: Option<&Path>, slot: AssetSlot) -> Vec<String> {
    let exts: &[&str] = match slot {
        AssetSlot::VertShader | AssetSlot::FragShader => &["wesl", "wgsl"],
        AssetSlot::Tex(_) => &["png", "jpg", "jpeg", "ktx2", "dds"],
        AssetSlot::MeshPath => &["glb", "gltf", "obj"],
    };
    let candidate_roots = [
        assets_root,
        Some(Path::new("assets")),
        Some(Path::new("examples/sandbox/assets")),
    ];
    let Some(root) = candidate_roots.into_iter().flatten().find(|p| p.is_dir()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
                && exts.iter().any(|allowed| ext.eq_ignore_ascii_case(allowed))
                && let Ok(rel) = path.strip_prefix(root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
                if out.len() >= ASSET_SCAN_CAP {
                    out.sort();
                    return out;
                }
            }
        }
    }
    out.sort();
    out
}

// ============================================================================
// 9. Widget Change Observers -> Live ECS POD Writeback
// ============================================================================

fn track_drag_state(state: &mut VedState, source: Entity, is_final: bool) {
    if is_final {
        if state.active_drag_widget == Some(source) {
            state.active_drag_widget = None;
        }
    } else {
        state.active_drag_widget = Some(source);
    }
}

fn on_number_change_f32(
    ev: On<ValueChange<f32>>,
    bindings: Query<&InspectorBinding>,
    mut state: ResMut<VedState>,
    mut commands: Commands,
) {
    track_drag_state(&mut state, ev.source, ev.is_final);
    commands
        .entity(ev.source)
        .insert(NumberInputValue::F32(ev.value));
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let val = ev.value;
    commands.queue(move |world: &mut World| apply_f32_target(world, binding, val));
}

fn on_number_change_f64(
    ev: On<ValueChange<f64>>,
    bindings: Query<&InspectorBinding>,
    mut state: ResMut<VedState>,
    mut commands: Commands,
) {
    track_drag_state(&mut state, ev.source, ev.is_final);
    commands
        .entity(ev.source)
        .insert(NumberInputValue::F64(ev.value));
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let val = ev.value;
    commands.queue(move |world: &mut World| apply_f64_target(world, binding, val));
}

fn on_number_change_i32(
    ev: On<ValueChange<i32>>,
    bindings: Query<&InspectorBinding>,
    mut state: ResMut<VedState>,
    mut commands: Commands,
) {
    track_drag_state(&mut state, ev.source, ev.is_final);
    commands
        .entity(ev.source)
        .insert(NumberInputValue::I32(ev.value));
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let val = ev.value;
    commands.queue(move |world: &mut World| apply_i32_target(world, binding, val));
}

fn on_number_change_i64(
    ev: On<ValueChange<i64>>,
    bindings: Query<&InspectorBinding>,
    mut state: ResMut<VedState>,
    mut commands: Commands,
) {
    track_drag_state(&mut state, ev.source, ev.is_final);
    commands
        .entity(ev.source)
        .insert(NumberInputValue::I64(ev.value));
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let val = ev.value;
    commands.queue(move |world: &mut World| apply_i64_target(world, binding, val));
}

fn on_bool_change(
    ev: On<ValueChange<bool>>,
    bindings: Query<&InspectorBinding>,
    mut commands: Commands,
) {
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let val = ev.value;
    commands.queue(move |world: &mut World| apply_bool_target(world, binding, val));
}

fn on_color_change(
    ev: On<ValueChange<Color>>,
    bindings: Query<&InspectorBinding>,
    mut state: ResMut<VedState>,
    mut commands: Commands,
) {
    track_drag_state(&mut state, ev.source, ev.is_final);
    let Ok(&binding) = bindings.get(ev.source) else {
        return;
    };
    let lin = ev.value.to_linear();
    let rgba = [lin.red, lin.green, lin.blue, lin.alpha];
    commands.queue(move |world: &mut World| apply_color_target(world, binding, rgba));
}

fn on_select_change(
    ev: On<ValueChange<Entity>>,
    opt_q: Query<&OptionIndex>,
    mut cache_q: Query<(&InspectorBinding, &mut SelectIndexCache)>,
    mut commands: Commands,
) {
    let Ok(&OptionIndex(idx)) = opt_q.get(ev.value) else {
        return;
    };
    let Ok((&binding, mut sel_cache)) = cache_q.get_mut(ev.source) else {
        return;
    };
    sel_cache.0 = idx;
    commands.queue(move |world: &mut World| apply_select_target(world, binding, idx));
}

fn on_text_enter(
    ev: On<FocusedInput<KeyboardInput>>,
    text_q: Query<(&EditableText, &InspectorBinding)>,
    mut commands: Commands,
) {
    if ev.input.key_code != KeyCode::Enter {
        return;
    }
    let widget = ev.event_target();
    let Ok((editable, &binding)) = text_q.get(widget) else {
        return;
    };
    let text = editable.value().to_string();
    commands.queue(move |world: &mut World| {
        if !apply_text_target(world, binding.entity, binding.target, &text) {
            sync_single_text_widget(world, widget, binding);
        }
    });
}

fn on_text_focus_lost(
    ev: On<FocusLost>,
    text_q: Query<(&EditableText, &InspectorBinding)>,
    mut commands: Commands,
) {
    let widget = ev.event_target();
    let Ok((editable, &binding)) = text_q.get(widget) else {
        return;
    };
    let text = editable.value().to_string();
    commands.queue(move |world: &mut World| {
        if !apply_text_target(world, binding.entity, binding.target, &text) {
            sync_single_text_widget(world, widget, binding);
        }
    });
}

fn apply_f32_target(world: &mut World, binding: InspectorBinding, val: f32) {
    let e = binding.entity;
    match binding.target {
        PodTarget::TransformPos(axis) => {
            if let Some(mut tf) = world.get_mut::<Transform>(e) {
                match axis {
                    0 => tf.translation.x = val,
                    1 => tf.translation.y = val,
                    _ => tf.translation.z = val,
                }
            }
        }
        PodTarget::TransformRotDeg(axis) => {
            let cur_rot = world.get::<Transform>(e).map(|tf| tf.rotation);
            let new_quat = if let Some(mut cache) = world.get_resource_mut::<InspectorEulerCache>()
            {
                if cache.entity != Some(e)
                    && let Some(rot) = cur_rot
                {
                    cache.sync_from_quat(e, rot);
                }
                cache.euler_deg[axis] = val;
                let q = cache.to_quat();
                cache.last_quat = q;
                Some(q)
            } else {
                None
            };
            if let Some(q) = new_quat
                && let Some(mut tf) = world.get_mut::<Transform>(e)
            {
                tf.rotation = q;
            }
        }
        PodTarget::TransformScale(axis) => {
            if let Some(mut tf) = world.get_mut::<Transform>(e) {
                match axis {
                    0 => tf.scale.x = val,
                    1 => tf.scale.y = val,
                    _ => tf.scale.z = val,
                }
            }
        }
        PodTarget::SurfaceMetallic => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.metallic = val.clamp(0.0, 1.0);
            }
        }
        PodTarget::SurfaceRoughness => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.roughness = val.clamp(0.0, 1.0);
            }
        }
        PodTarget::ShaderUniform(r, c) => {
            if let Some(mut su) = world.get_mut::<ShaderUniforms>(e)
                && r < 8
                && c < 4
            {
                su.params[r][c] = val;
            }
        }
        PodTarget::MeshDim(idx) => {
            if let Some(mut ms) = world.get_mut::<MeshSource>(e)
                && idx < 4
            {
                ms.dims[idx] = val;
            }
        }
        PodTarget::LightIntensity => {
            if let Some(mut lp) = world.get_mut::<LightParams>(e) {
                lp.intensity = val.max(0.0);
            }
        }
        PodTarget::LightRange => {
            if let Some(mut lp) = world.get_mut::<LightParams>(e) {
                lp.range = val.max(0.0);
            }
        }
        PodTarget::CameraFov => {
            if let Some(mut cp) = world.get_mut::<CameraParams>(e) {
                cp.fov_deg = val.clamp(5.0, 170.0);
            }
        }
        PodTarget::CameraNear => {
            if let Some(mut cp) = world.get_mut::<CameraParams>(e) {
                cp.near = val.max(0.001);
            }
        }
        PodTarget::CameraFar => {
            if let Some(mut cp) = world.get_mut::<CameraParams>(e) {
                cp.far = val.max(1.0);
            }
        }
        PodTarget::GenericField {
            handle,
            offset,
            type_tag,
            sub_idx,
            ..
        } => {
            let mut buf = Vec::new();
            if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                if type_tag == FIELD_TYPE_QUAT {
                    let off = offset as usize;
                    let q = Quat::from_xyzw(
                        read_f32(&buf, off).unwrap_or(0.0),
                        read_f32(&buf, off + 4).unwrap_or(0.0),
                        read_f32(&buf, off + 8).unwrap_or(0.0),
                        read_f32(&buf, off + 12).unwrap_or(1.0),
                    );
                    let (y, x, z) = q.to_euler(EulerRot::YXZ);
                    let mut deg = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
                    if (sub_idx as usize) < 3 {
                        deg[sub_idx as usize] = val;
                    }
                    let nq = Quat::from_euler(
                        EulerRot::YXZ,
                        deg[1].to_radians(),
                        deg[0].to_radians(),
                        deg[2].to_radians(),
                    );
                    write_f32(&mut buf, off, nq.x);
                    write_f32(&mut buf, off + 4, nq.y);
                    write_f32(&mut buf, off + 8, nq.z);
                    write_f32(&mut buf, off + 12, nq.w);
                } else {
                    let elem_off = offset as usize + (sub_idx as usize) * 4;
                    write_f32(&mut buf, elem_off, val);
                }
                let _ = world.write_pod_component(e, handle, &buf);
            }
        }
        _ => {}
    }
}

fn apply_f64_target(world: &mut World, binding: InspectorBinding, val: f64) {
    if let PodTarget::GenericField { handle, offset, .. } = binding.target {
        let mut buf = Vec::new();
        if world
            .read_pod_component_into(binding.entity, handle, &mut buf)
            .is_some()
        {
            write_f64(&mut buf, offset as usize, val);
            let _ = world.write_pod_component(binding.entity, handle, &buf);
        }
    }
}

fn apply_i32_target(world: &mut World, binding: InspectorBinding, val: i32) {
    if let PodTarget::GenericField {
        handle,
        offset,
        type_tag,
        ..
    } = binding.target
    {
        let mut buf = Vec::new();
        if world
            .read_pod_component_into(binding.entity, handle, &mut buf)
            .is_some()
        {
            let off = offset as usize;
            match type_tag {
                FIELD_TYPE_U8 => write_u8(&mut buf, off, val.clamp(0, 255) as u8),
                FIELD_TYPE_I8 => write_i8(&mut buf, off, val.clamp(-128, 127) as i8),
                FIELD_TYPE_U16 => write_u16(&mut buf, off, val.clamp(0, 65535) as u16),
                FIELD_TYPE_I16 => write_i16(
                    &mut buf,
                    off,
                    val.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                ),
                _ => write_i32(&mut buf, off, val),
            }
            let _ = world.write_pod_component(binding.entity, handle, &buf);
        }
    }
}

fn apply_i64_target(world: &mut World, binding: InspectorBinding, val: i64) {
    let e = binding.entity;
    match binding.target {
        PodTarget::SurfaceShaderDefs => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.shader_defs = val.clamp(0, u32::MAX as i64) as u32;
            }
        }
        PodTarget::GenericField {
            handle,
            offset,
            type_tag,
            ..
        } => {
            let mut buf = Vec::new();
            if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                let off = offset as usize;
                match type_tag {
                    FIELD_TYPE_U32 | FIELD_TYPE_ENUM => {
                        write_u32(&mut buf, off, val.clamp(0, u32::MAX as i64) as u32)
                    }
                    FIELD_TYPE_U64 => write_u64(&mut buf, off, val.max(0) as u64),
                    _ => write_i64(&mut buf, off, val),
                }
                let _ = world.write_pod_component(e, handle, &buf);
            }
        }
        _ => {}
    }
}

fn apply_bool_target(world: &mut World, binding: InspectorBinding, val: bool) {
    let e = binding.entity;
    match binding.target {
        PodTarget::SurfaceUnlit => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.unlit = u8::from(val);
            }
        }
        PodTarget::LightShadows => {
            if let Some(mut lp) = world.get_mut::<LightParams>(e) {
                lp.shadows_enabled = u8::from(val);
            }
        }
        PodTarget::CameraActive => {
            if let Some(mut cp) = world.get_mut::<CameraParams>(e) {
                cp.active = u8::from(val);
            }
        }
        PodTarget::GenericField { handle, offset, .. } => {
            let mut buf = Vec::new();
            if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                write_u8(&mut buf, offset as usize, u8::from(val));
                let _ = world.write_pod_component(e, handle, &buf);
            }
        }
        PodTarget::GenericOptionEntityToggle { handle, offset, .. } => {
            if !val {
                let mut buf = Vec::new();
                if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                    write_u64(&mut buf, offset as usize, 0);
                    let _ = world.write_pod_component(e, handle, &buf);
                }
            } else if let Some(mut state) = world.get_resource_mut::<VedState>() {
                show_toast(&mut state, "Assign Option<Entity> from script or API");
            }
        }
        _ => {}
    }
}

fn apply_color_target(world: &mut World, binding: InspectorBinding, rgba: [f32; 4]) {
    let e = binding.entity;
    match binding.target {
        PodTarget::SurfaceBaseColor => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.base_color = rgba;
            }
        }
        PodTarget::SurfaceEmissive => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.emissive = rgba;
            }
        }
        PodTarget::LightColor => {
            if let Some(mut lp) = world.get_mut::<LightParams>(e) {
                lp.color = rgba;
            }
        }
        PodTarget::CameraClearColor => {
            if let Some(mut cp) = world.get_mut::<CameraParams>(e) {
                cp.clear_color = rgba;
            }
        }
        _ => {}
    }
}

fn apply_select_target(world: &mut World, binding: InspectorBinding, idx: usize) {
    let e = binding.entity;
    match binding.target {
        PodTarget::SurfaceAlphaMode => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.alpha_mode = idx.min(3) as u8;
            }
        }
        PodTarget::SurfaceCullMode => {
            if let Some(mut sp) = world.get_mut::<SurfaceParams>(e) {
                sp.cull_mode = idx.min(2) as u8;
            }
        }
        PodTarget::MeshKind => {
            if let Some(mut ms) = world.get_mut::<MeshSource>(e) {
                ms.kind = idx.min(4) as u8;
            }
        }
        PodTarget::LightKind => {
            if let Some(mut lp) = world.get_mut::<LightParams>(e) {
                lp.kind = idx.min(2) as u8;
            }
        }
        PodTarget::GenericField { handle, offset, .. } => {
            let mut buf = Vec::new();
            if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                write_u32(&mut buf, offset as usize, idx as u32);
                let _ = world.write_pod_component(e, handle, &buf);
            }
        }
        _ => {}
    }
}

fn apply_text_target(world: &mut World, entity: Entity, target: PodTarget, text: &str) -> bool {
    match target {
        PodTarget::EntityNameStr => {
            if text.len() > 64 {
                if let Some(mut state) = world.get_resource_mut::<VedState>() {
                    show_toast(&mut state, "EntityName exceeds 64 UTF-8 bytes");
                }
                return false;
            }
            if let Some(mut name) = world.get_mut::<EntityName>(entity) {
                let next = InlineStr::<64>::from_str_trunc(text);
                if name.0 != next {
                    name.0 = next;
                    if let Some(mut state) = world.get_resource_mut::<VedState>() {
                        state.picker_revision = state.picker_revision.wrapping_add(1);
                    }
                }
            }
            true
        }
        PodTarget::SurfaceAssetPath(slot_idx) => {
            if text.len() > 128 {
                if let Some(mut state) = world.get_resource_mut::<VedState>() {
                    show_toast(&mut state, "Asset path exceeds 128 UTF-8 bytes");
                }
                return false;
            }
            if let Some(mut sa) = world.get_mut::<SurfaceAssets>(entity) {
                let next = InlineStr::<128>::from_str_trunc(text);
                match slot_idx {
                    0 => sa.vert_shader = next,
                    1 => sa.frag_shader = next,
                    i @ 2..=5 => sa.tex_paths[i - 2] = next,
                    _ => {}
                }
            }
            true
        }
        PodTarget::MeshPath => {
            if text.len() > 128 {
                if let Some(mut state) = world.get_resource_mut::<VedState>() {
                    show_toast(&mut state, "Mesh path exceeds 128 UTF-8 bytes");
                }
                return false;
            }
            if let Some(mut ms) = world.get_mut::<MeshSource>(entity) {
                ms.path = InlineStr::<128>::from_str_trunc(text);
            }
            true
        }
        PodTarget::GenericField {
            handle,
            offset,
            size,
            ..
        } => {
            let max_bytes = size.saturating_sub(4) as usize;
            if text.len() > max_bytes {
                if let Some(mut state) = world.get_resource_mut::<VedState>() {
                    show_toast(
                        &mut state,
                        format!("String exceeds {max_bytes} UTF-8 bytes"),
                    );
                }
                return false;
            }
            let mut buf = Vec::new();
            if world
                .read_pod_component_into(entity, handle, &mut buf)
                .is_some()
            {
                write_inline_str(&mut buf, offset as usize, size as usize, text);
                let _ = world.write_pod_component(entity, handle, &buf);
            }
            true
        }
        _ => true,
    }
}

fn sync_single_text_widget(world: &mut World, widget: Entity, binding: InspectorBinding) {
    let val = read_text_binding(world, binding);
    if let Some(mut ed) = world.get_mut::<EditableText>(widget) {
        set_editable_text_if_changed(&mut ed, &val);
    }
}

// ============================================================================
// 10. 10 Hz Live Value Sync & Component `Live` Pulse Dots
// ============================================================================

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_sync_inspector_values(world: &mut World) {
    // Safety net: clear `active_drag_widget` if primary mouse button is no longer held.
    let left_down = world
        .get_resource::<ButtonInput<MouseButton>>()
        .is_some_and(|m| m.pressed(MouseButton::Left));
    if !left_down
        && world
            .get_resource::<VedState>()
            .is_some_and(|s| s.active_drag_widget.is_some())
        && let Some(mut state) = world.get_resource_mut::<VedState>()
    {
        state.active_drag_widget = None;
    }

    let Some((open, active_tab, selected, active_drag)) = world
        .get_resource::<VedState>()
        .map(|s| (s.open, s.active_tab, s.selected, s.active_drag_widget))
    else {
        return;
    };
    if !open || active_tab != VedTab::Entity {
        return;
    }

    let dt = world.get_resource::<Time>().map_or(0.0, Time::delta_secs);
    let paused = world
        .get_resource::<SimTransport>()
        .is_some_and(|t| t.paused);
    let tick_10hz = world
        .get_resource::<VedTelemetry>()
        .is_some_and(|t| t.timer.just_finished());

    // Always decay `Live` pulse timers smoothly; sample ticks at 10 Hz.
    update_live_pulse_dots(world, dt, paused, tick_10hz);

    if !tick_10hz {
        return;
    }
    let Some(entity) = selected else {
        return;
    };

    let focused_ent = world.get_resource::<InputFocus>().and_then(|f| f.get());

    world.resource_scope::<EntityTabScratch, _>(|world, mut scratch| {
        world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
            // Refresh Euler cache if Transform::rotation changed externally while not actively dragged/focused.
            if let Some(tf_rot) = world.get::<Transform>(entity).map(|tf| tf.rotation) {
                let mut rot_editing = false;
                for (w, b) in qs.bindings_q.iter(world) {
                    if matches!(b.target, PodTarget::TransformRotDeg(_))
                        && (active_drag == Some(w)
                            || is_entity_or_descendant(world, focused_ent, w))
                    {
                        rot_editing = true;
                        break;
                    }
                }
                if !rot_editing
                    && let Some(mut cache) = world.get_resource_mut::<InspectorEulerCache>()
                {
                    let _ = cache.ensure_for(entity, tf_rot);
                }
            }

            scratch.sync_widgets.clear();
            for (w, &b) in qs.bindings_q.iter(world) {
                if b.entity == entity {
                    scratch.sync_widgets.push((w, b));
                }
            }

            for (loaded, _) in scratch.pod_cache.values_mut() {
                *loaded = false;
            }
            for i in 0..scratch.sync_widgets.len() {
                let (widget, binding) = scratch.sync_widgets[i];
                if active_drag == Some(widget)
                    || is_entity_or_descendant(world, focused_ent, widget)
                {
                    continue;
                }
                sync_widget_from_world(world, widget, binding, &mut scratch.pod_cache);
            }

            // Update GlobalTransform summary text if present.
            let expanded = world
                .get_resource::<EntityTabBuildCache>()
                .is_some_and(|c| c.global_tf_expanded);
            let glyph = if expanded { "▾" } else { "▸" };
            scratch.gt_updates.clear();
            for (txt_ent, gt_ref) in qs.gt_q.iter(world) {
                if let Some(gt) = world.get::<GlobalTransform>(gt_ref.0) {
                    let (_, _, pos) = gt.to_scale_rotation_translation();
                    scratch.scratch_str.clear();
                    let _ = write!(
                        &mut scratch.scratch_str,
                        "{glyph} world: ({:.2}, {:.2}, {:.2})",
                        pos.x, pos.y, pos.z
                    );
                    if world
                        .get::<Text>(txt_ent)
                        .is_some_and(|t| t.0 != scratch.scratch_str)
                    {
                        let s = scratch.scratch_str.clone();
                        scratch.gt_updates.push((txt_ent, s));
                    }
                }
            }
            for (txt_ent, s) in scratch.gt_updates.drain(..) {
                if let Some(mut t) = world.get_mut::<Text>(txt_ent) {
                    t.0 = s;
                }
            }

            // Update clickable Entity chip labels.
            scratch.chip_updates.clear();
            for (txt_ent, chip) in qs.chip_q.iter(world) {
                let entry = scratch
                    .pod_cache
                    .entry(chip.handle.0)
                    .or_insert_with(|| (false, Vec::new()));
                if !entry.0 {
                    entry.1.clear();
                    let _ = world.read_pod_component_into(chip.entity, chip.handle, &mut entry.1);
                    entry.0 = true;
                }
                let bits = read_u64(&entry.1, chip.offset as usize).unwrap_or(0);
                let target = (bits != 0).then(|| Entity::try_from_bits(bits)).flatten();
                scratch.chip_labels.clear();
                if let Some(t) = target
                    && let Some(en) = world.get::<EntityName>(t)
                {
                    scratch.chip_labels.insert(t, en.0.as_str().to_owned());
                }
                let text = format_entity_chip(target, &scratch.chip_labels);
                let color = if target.is_some() {
                    theme::ACCENT_BLUE
                } else {
                    theme::TEXT_MUTED
                };
                scratch
                    .chip_updates
                    .push((txt_ent, chip.btn_entity, target, text, color));
            }
            for (txt_ent, btn_ent, target, s, color) in scratch.chip_updates.drain(..) {
                if world.get::<Text>(txt_ent).is_some_and(|t| t.0 != s)
                    && let Some(mut t) = world.get_mut::<Text>(txt_ent)
                {
                    t.0 = s;
                }
                if world
                    .get::<TextColor>(txt_ent)
                    .is_some_and(|tc| tc.0 != color)
                    && let Some(mut tc) = world.get_mut::<TextColor>(txt_ent)
                {
                    tc.0 = color;
                }
                if world
                    .get::<EntityChipTarget>(btn_ent)
                    .is_some_and(|ct| ct.0 != target)
                    && let Some(mut ct) = world.get_mut::<EntityChipTarget>(btn_ent)
                {
                    ct.0 = target;
                }
            }
        });
    });
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn update_live_pulse_dots(world: &mut World, dt: f32, paused: bool, tick_10hz: bool) {
    world.resource_scope::<EntityTabScratch, _>(|world, mut scratch| {
        if !tick_10hz && !scratch.has_active_pulse {
            return;
        }
        world.resource_scope::<EntityTabQueries, _>(|world, mut qs| {
            scratch.pulse_cards.clear();
            for (card_ent, card) in qs.cards_q.iter(world) {
                scratch.pulse_cards.push((
                    card_ent,
                    card.entity,
                    card.handle,
                    card.last_tick,
                    card.pulse_rem,
                ));
            }
            if scratch.pulse_cards.is_empty() {
                scratch.has_active_pulse = false;
                return;
            }

            scratch.active_pulses.clear();
            let mut any_pulse = false;
            for idx in 0..scratch.pulse_cards.len() {
                let (card_ent, target_ent, handle, last_tick, old_pulse_rem) =
                    scratch.pulse_cards[idx];
                let mut pulse_rem = (old_pulse_rem - dt).max(0.0);
                let mut next_tick = last_tick;
                if tick_10hz
                    && !paused
                    && let Some(t) =
                        world.read_pod_component_into(target_ent, handle, &mut scratch.pulse_buf)
                    && t != last_tick
                {
                    next_tick = t;
                    pulse_rem = 0.45;
                }
                if pulse_rem > 0.0 {
                    any_pulse = true;
                }
                scratch.active_pulses.insert(card_ent, pulse_rem);
                let tick_changed = last_tick != next_tick;
                let pulse_changed = (old_pulse_rem - pulse_rem).abs() > f32::EPSILON;
                if (tick_changed || pulse_changed)
                    && let Some(mut card) = world.get_mut::<CompLiveCard>(card_ent)
                {
                    if tick_changed {
                        card.last_tick = next_tick;
                    }
                    if pulse_changed {
                        card.pulse_rem = pulse_rem;
                    }
                }
            }
            scratch.has_active_pulse = any_pulse;

            scratch.pulse_dots.clear();
            for (dot_ent, d) in qs.dots_q.iter(world) {
                scratch.pulse_dots.push((dot_ent, d.0));
            }
            for idx in 0..scratch.pulse_dots.len() {
                let (dot_ent, card_ent) = scratch.pulse_dots[idx];
                let pulse = scratch.active_pulses.get(&card_ent).copied().unwrap_or(0.0);
                let target = if pulse > 0.0 {
                    theme::ACCENT_GREEN
                } else {
                    theme::TEXT_MUTED
                };
                if world
                    .get::<TextColor>(dot_ent)
                    .is_some_and(|tc| tc.0 != target)
                    && let Some(mut tc) = world.get_mut::<TextColor>(dot_ent)
                {
                    tc.0 = target;
                }
            }
        });
    });
}

fn is_entity_or_descendant(world: &World, focused: Option<Entity>, ancestor: Entity) -> bool {
    let Some(mut cur) = focused else {
        return false;
    };
    while cur != ancestor {
        let Some(parent) = world.get::<ChildOf>(cur).map(ChildOf::parent) else {
            return false;
        };
        cur = parent;
    }
    true
}

fn sync_widget_from_world(
    world: &mut World,
    widget: Entity,
    binding: InspectorBinding,
    pod_cache: &mut HashMap<u32, (bool, Vec<u8>)>,
) {
    let e = binding.entity;
    match binding.target {
        PodTarget::TransformPos(axis) => {
            if let Some(tf) = world.get::<Transform>(e) {
                sync_f32_widget(world, widget, tf.translation[axis]);
            }
        }
        PodTarget::TransformRotDeg(axis) => {
            if let Some(cache) = world.get_resource::<InspectorEulerCache>() {
                sync_f32_widget(world, widget, cache.euler_deg[axis]);
            }
        }
        PodTarget::TransformScale(axis) => {
            if let Some(tf) = world.get::<Transform>(e) {
                sync_f32_widget(world, widget, tf.scale[axis]);
            }
        }
        PodTarget::EntityNameStr => {
            let needs_update = {
                let s = world.get::<EntityName>(e).map_or("", |n| n.0.as_str());
                world
                    .get::<EditableText>(widget)
                    .is_some_and(|ed| ed.value() != s)
                    .then(|| s.to_owned())
            };
            if let Some(s) = needs_update
                && let Some(mut ed) = world.get_mut::<EditableText>(widget)
            {
                set_editable_text_if_changed(&mut ed, &s);
            }
        }
        PodTarget::SurfaceAssetPath(slot) => {
            let needs_update = {
                let s = world.get::<SurfaceAssets>(e).map_or("", |a| match slot {
                    0 => a.vert_shader.as_str(),
                    1 => a.frag_shader.as_str(),
                    2..=5 => a.tex_paths[slot - 2].as_str(),
                    _ => "",
                });
                world
                    .get::<EditableText>(widget)
                    .is_some_and(|ed| ed.value() != s)
                    .then(|| s.to_owned())
            };
            if let Some(s) = needs_update
                && let Some(mut ed) = world.get_mut::<EditableText>(widget)
            {
                set_editable_text_if_changed(&mut ed, &s);
            }
        }
        PodTarget::MeshPath => {
            let needs_update = {
                let s = world.get::<MeshSource>(e).map_or("", |m| m.path.as_str());
                world
                    .get::<EditableText>(widget)
                    .is_some_and(|ed| ed.value() != s)
                    .then(|| s.to_owned())
            };
            if let Some(s) = needs_update
                && let Some(mut ed) = world.get_mut::<EditableText>(widget)
            {
                set_editable_text_if_changed(&mut ed, &s);
            }
        }
        PodTarget::SurfaceBaseColor => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_color_widget(world, widget, sp.base_color);
            }
        }
        PodTarget::SurfaceEmissive => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_color_widget(world, widget, sp.emissive);
            }
        }
        PodTarget::SurfaceMetallic => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_f32_widget(world, widget, sp.metallic);
            }
        }
        PodTarget::SurfaceRoughness => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_f32_widget(world, widget, sp.roughness);
            }
        }
        PodTarget::SurfaceUnlit => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_bool_widget(world, widget, sp.unlit != 0);
            }
        }
        PodTarget::SurfaceAlphaMode => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_select_widget(world, widget, (sp.alpha_mode as usize).min(3));
            }
        }
        PodTarget::SurfaceCullMode => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_select_widget(world, widget, (sp.cull_mode as usize).min(2));
            }
        }
        PodTarget::SurfaceShaderDefs => {
            if let Some(sp) = world.get::<SurfaceParams>(e) {
                sync_i64_widget(world, widget, sp.shader_defs as i64);
            }
        }
        PodTarget::ShaderUniform(r, c) => {
            if let Some(su) = world.get::<ShaderUniforms>(e)
                && r < 8
                && c < 4
            {
                sync_f32_widget(world, widget, su.params[r][c]);
            }
        }
        PodTarget::MeshKind => {
            if let Some(ms) = world.get::<MeshSource>(e) {
                sync_select_widget(world, widget, (ms.kind as usize).min(4));
            }
        }
        PodTarget::MeshDim(idx) => {
            if let Some(ms) = world.get::<MeshSource>(e)
                && idx < 4
            {
                sync_f32_widget(world, widget, ms.dims[idx]);
            }
        }
        PodTarget::LightKind => {
            if let Some(lp) = world.get::<LightParams>(e) {
                sync_select_widget(world, widget, (lp.kind as usize).min(2));
            }
        }
        PodTarget::LightColor => {
            if let Some(lp) = world.get::<LightParams>(e) {
                sync_color_widget(world, widget, lp.color);
            }
        }
        PodTarget::LightIntensity => {
            if let Some(lp) = world.get::<LightParams>(e) {
                sync_f32_widget(world, widget, lp.intensity);
            }
        }
        PodTarget::LightRange => {
            if let Some(lp) = world.get::<LightParams>(e) {
                sync_f32_widget(world, widget, lp.range);
            }
        }
        PodTarget::LightShadows => {
            if let Some(lp) = world.get::<LightParams>(e) {
                sync_bool_widget(world, widget, lp.shadows_enabled != 0);
            }
        }
        PodTarget::CameraClearColor => {
            if let Some(cp) = world.get::<CameraParams>(e) {
                sync_color_widget(world, widget, cp.clear_color);
            }
        }
        PodTarget::CameraFov => {
            if let Some(cp) = world.get::<CameraParams>(e) {
                sync_f32_widget(world, widget, cp.fov_deg);
            }
        }
        PodTarget::CameraNear => {
            if let Some(cp) = world.get::<CameraParams>(e) {
                sync_f32_widget(world, widget, cp.near);
            }
        }
        PodTarget::CameraFar => {
            if let Some(cp) = world.get::<CameraParams>(e) {
                sync_f32_widget(world, widget, cp.far);
            }
        }
        PodTarget::CameraActive => {
            if let Some(cp) = world.get::<CameraParams>(e) {
                sync_bool_widget(world, widget, cp.active != 0);
            }
        }
        PodTarget::GenericField {
            handle,
            offset,
            size,
            type_tag,
            sub_idx,
        } => {
            let entry = pod_cache
                .entry(handle.0)
                .or_insert_with(|| (false, Vec::new()));
            if !entry.0 {
                entry.1.clear();
                let _ = world.read_pod_component_into(e, handle, &mut entry.1);
                entry.0 = true;
            }
            let buf = &entry.1;
            let off = offset as usize;
            match type_tag {
                FIELD_TYPE_BOOL => {
                    sync_bool_widget(world, widget, read_u8(buf, off).is_some_and(|b| b != 0));
                }
                FIELD_TYPE_U8 => {
                    sync_i32_widget(world, widget, read_u8(buf, off).unwrap_or(0) as i32);
                }
                FIELD_TYPE_I8 => {
                    sync_i32_widget(world, widget, read_i8(buf, off).unwrap_or(0) as i32);
                }
                FIELD_TYPE_U16 => {
                    sync_i32_widget(world, widget, read_u16(buf, off).unwrap_or(0) as i32);
                }
                FIELD_TYPE_I16 => {
                    sync_i32_widget(world, widget, read_i16(buf, off).unwrap_or(0) as i32);
                }
                FIELD_TYPE_U32 => {
                    sync_i64_widget(world, widget, read_u32(buf, off).unwrap_or(0) as i64);
                }
                FIELD_TYPE_I32 => {
                    sync_i32_widget(world, widget, read_i32(buf, off).unwrap_or(0));
                }
                FIELD_TYPE_U64 => {
                    sync_i64_widget(
                        world,
                        widget,
                        read_u64(buf, off).unwrap_or(0).min(i64::MAX as u64) as i64,
                    );
                }
                FIELD_TYPE_I64 => {
                    sync_i64_widget(world, widget, read_i64(buf, off).unwrap_or(0));
                }
                FIELD_TYPE_F32 | FIELD_TYPE_VEC2 | FIELD_TYPE_VEC3 | FIELD_TYPE_VEC4
                | FIELD_TYPE_MAT4 => {
                    let v = read_f32(buf, off + (sub_idx as usize) * 4).unwrap_or(0.0);
                    sync_f32_widget(world, widget, v);
                }
                FIELD_TYPE_QUAT => {
                    let q = Quat::from_xyzw(
                        read_f32(buf, off).unwrap_or(0.0),
                        read_f32(buf, off + 4).unwrap_or(0.0),
                        read_f32(buf, off + 8).unwrap_or(0.0),
                        read_f32(buf, off + 12).unwrap_or(1.0),
                    );
                    let (y, x, z) = q.to_euler(EulerRot::YXZ);
                    let deg = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
                    if let Some(&v) = deg.get(sub_idx as usize) {
                        sync_f32_widget(world, widget, v);
                    }
                }
                FIELD_TYPE_F64 => {
                    sync_f64_widget(world, widget, read_f64(buf, off).unwrap_or(0.0));
                }
                FIELD_TYPE_INLINE_STR => {
                    let s = read_inline_str(buf, off, size as usize);
                    if world
                        .get::<EditableText>(widget)
                        .is_some_and(|ed| ed.value() != s.as_str())
                        && let Some(mut ed) = world.get_mut::<EditableText>(widget)
                    {
                        set_editable_text_if_changed(&mut ed, &s);
                    }
                }
                FIELD_TYPE_ENUM => {
                    let disc = read_u32(buf, off).unwrap_or(0);
                    if world.get::<SelectIndexCache>(widget).is_some() {
                        sync_select_widget(world, widget, disc as usize);
                    } else {
                        sync_i64_widget(world, widget, disc as i64);
                    }
                }
                _ => {}
            }
        }
        PodTarget::GenericOptionEntityToggle { handle, offset, .. } => {
            let entry = pod_cache
                .entry(handle.0)
                .or_insert_with(|| (false, Vec::new()));
            if !entry.0 {
                entry.1.clear();
                let _ = world.read_pod_component_into(e, handle, &mut entry.1);
                entry.0 = true;
            }
            let bits = read_u64(&entry.1, offset as usize).unwrap_or(0);
            sync_bool_widget(world, widget, bits != 0);
        }
    }
}

fn sync_f32_widget(world: &mut World, widget: Entity, val: f32) {
    if let Some(&NumberInputValue::F32(cur)) = world.get::<NumberInputValue>(widget)
        && (cur - val).abs() > 1e-4
    {
        world.entity_mut(widget).insert(NumberInputValue::F32(val));
    }
}

fn sync_f64_widget(world: &mut World, widget: Entity, val: f64) {
    if let Some(&NumberInputValue::F64(cur)) = world.get::<NumberInputValue>(widget)
        && (cur - val).abs() > 1e-6
    {
        world.entity_mut(widget).insert(NumberInputValue::F64(val));
    }
}

fn sync_i32_widget(world: &mut World, widget: Entity, val: i32) {
    if let Some(&NumberInputValue::I32(cur)) = world.get::<NumberInputValue>(widget)
        && cur != val
    {
        world.entity_mut(widget).insert(NumberInputValue::I32(val));
    }
}

fn sync_i64_widget(world: &mut World, widget: Entity, val: i64) {
    if let Some(&NumberInputValue::I64(cur)) = world.get::<NumberInputValue>(widget)
        && cur != val
    {
        world.entity_mut(widget).insert(NumberInputValue::I64(val));
    }
}

fn sync_bool_widget(world: &mut World, widget: Entity, val: bool) {
    let has = world.get::<Checked>(widget).is_some();
    if has != val {
        let mut em = world.entity_mut(widget);
        if val {
            em.insert(Checked);
        } else {
            em.remove::<Checked>();
        }
    }
}

fn sync_color_widget(world: &mut World, widget: Entity, rgba: [f32; 4]) {
    if let Some(ColorInputValue(cur)) = world.get::<ColorInputValue>(widget) {
        let c = cur.to_linear();
        let diff = (c.red - rgba[0]).abs()
            + (c.green - rgba[1]).abs()
            + (c.blue - rgba[2]).abs()
            + (c.alpha - rgba[3]).abs();
        if diff > 1e-3 {
            let next = Color::linear_rgba(rgba[0], rgba[1], rgba[2], rgba[3]);
            world.entity_mut(widget).insert(ColorInputValue(next));
        }
    }
}

fn sync_select_widget(world: &mut World, widget: Entity, idx: usize) {
    let changed = world
        .get::<SelectIndexCache>(widget)
        .is_some_and(|c| c.0 != idx);
    if !changed {
        return;
    }
    if let Some(mut c) = world.get_mut::<SelectIndexCache>(widget) {
        c.0 = idx;
    }
    let mut target_row = None;
    let mut stack = vec![widget];
    while let Some(cur) = stack.pop() {
        if world.get::<FeathersListRow>(cur).is_some()
            && world.get::<OptionIndex>(cur).is_some_and(|o| o.0 == idx)
        {
            target_row = Some(cur);
            break;
        }
        if let Some(children) = world.get::<Children>(cur) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    if let Some(row) = target_row {
        world.trigger(SetSelected {
            entity: widget,
            row,
        });
    }
}

fn read_text_binding(world: &World, binding: InspectorBinding) -> String {
    let e = binding.entity;
    match binding.target {
        PodTarget::EntityNameStr => world
            .get::<EntityName>(e)
            .map_or_else(String::new, |n| n.0.as_str().to_owned()),
        PodTarget::SurfaceAssetPath(slot_idx) => {
            world
                .get::<SurfaceAssets>(e)
                .map_or_else(String::new, |sa| {
                    match slot_idx {
                        0 => sa.vert_shader.as_str(),
                        1 => sa.frag_shader.as_str(),
                        i @ 2..=5 => sa.tex_paths[i - 2].as_str(),
                        _ => "",
                    }
                    .to_owned()
                })
        }
        PodTarget::MeshPath => world
            .get::<MeshSource>(e)
            .map_or_else(String::new, |ms| ms.path.as_str().to_owned()),
        PodTarget::GenericField {
            handle,
            offset,
            size,
            ..
        } => {
            let mut buf = Vec::new();
            if world.read_pod_component_into(e, handle, &mut buf).is_some() {
                read_inline_str(&buf, offset as usize, size as usize)
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

fn set_editable_text_if_changed(editable: &mut EditableText, next: &str) {
    if editable.value() != next {
        editable.queue_edit(TextEdit::SelectAll);
        editable.queue_edit(TextEdit::Insert(next.into()));
    }
}

fn format_entity_chip(target: Option<Entity>, labels: &HashMap<Entity, String>) -> String {
    match target {
        Some(e) => match labels.get(&e) {
            Some(n) if !n.is_empty() => format!("{n} (#{})", e.index()),
            _ => format!("#{}", e.index()),
        },
        None => "None (0)".to_owned(),
    }
}

// ============================================================================
// 11. `Copy as .kratu` Formatter & POD Byte Helpers
// ============================================================================

fn format_component_as_kratu(
    world: &World,
    entity: Entity,
    handle: HandleId,
    comp_name: &str,
) -> String {
    match comp_name {
        "Transform" => {
            if let Some(tf) = world.get::<Transform>(entity) {
                return format!(
                    "Transform {{\n    translation: vec3({:.3}, {:.3}, {:.3}),\n    rotation: quat({:.4}, {:.4}, {:.4}, {:.4}),\n    scale: vec3({:.3}, {:.3}, {:.3}),\n}}",
                    tf.translation.x,
                    tf.translation.y,
                    tf.translation.z,
                    tf.rotation.x,
                    tf.rotation.y,
                    tf.rotation.z,
                    tf.rotation.w,
                    tf.scale.x,
                    tf.scale.y,
                    tf.scale.z,
                );
            }
        }
        "GlobalTransform" => {
            if let Some(gt) = world.get::<GlobalTransform>(entity) {
                let (s, r, t) = gt.to_scale_rotation_translation();
                return format!(
                    "// GlobalTransform (read-only)\n// translation: vec3({:.3}, {:.3}, {:.3})\n// rotation: quat({:.4}, {:.4}, {:.4}, {:.4})\n// scale: vec3({:.3}, {:.3}, {:.3})",
                    t.x, t.y, t.z, r.x, r.y, r.z, r.w, s.x, s.y, s.z
                );
            }
        }
        "EntityName" => {
            if let Some(n) = world.get::<EntityName>(entity) {
                return format!("EntityName(\"{}\")", escape_kratu_str(n.0.as_str()));
            }
        }
        "SurfaceParams" => {
            if let Some(sp) = world.get::<SurfaceParams>(entity) {
                return format!(
                    "SurfaceParams {{\n    base_color: vec4({:.3}, {:.3}, {:.3}, {:.3}),\n    emissive: vec4({:.3}, {:.3}, {:.3}, {:.3}),\n    metallic: {:.3},\n    roughness: {:.3},\n    unlit: {},\n    alpha_mode: {},\n    cull_mode: {},\n    shader_defs: {},\n}}",
                    sp.base_color[0],
                    sp.base_color[1],
                    sp.base_color[2],
                    sp.base_color[3],
                    sp.emissive[0],
                    sp.emissive[1],
                    sp.emissive[2],
                    sp.emissive[3],
                    sp.metallic,
                    sp.roughness,
                    sp.unlit,
                    sp.alpha_mode,
                    sp.cull_mode,
                    sp.shader_defs,
                );
            }
        }
        "SurfaceAssets" => {
            if let Some(sa) = world.get::<SurfaceAssets>(entity) {
                return format!(
                    "SurfaceAssets {{\n    vert_shader: \"{}\",\n    frag_shader: \"{}\",\n    tex_paths: [\"{}\", \"{}\", \"{}\", \"{}\"],\n}}",
                    escape_kratu_str(sa.vert_shader.as_str()),
                    escape_kratu_str(sa.frag_shader.as_str()),
                    escape_kratu_str(sa.tex_paths[0].as_str()),
                    escape_kratu_str(sa.tex_paths[1].as_str()),
                    escape_kratu_str(sa.tex_paths[2].as_str()),
                    escape_kratu_str(sa.tex_paths[3].as_str()),
                );
            }
        }
        "ShaderUniforms" => {
            if let Some(su) = world.get::<ShaderUniforms>(entity) {
                let mut out = String::from("ShaderUniforms {\n    params: [\n");
                for r in su.params {
                    out.push_str(&format!(
                        "        vec4({:.3}, {:.3}, {:.3}, {:.3}),\n",
                        r[0], r[1], r[2], r[3]
                    ));
                }
                out.push_str("    ],\n}");
                return out;
            }
        }
        "MeshSource" => {
            if let Some(ms) = world.get::<MeshSource>(entity) {
                return format!(
                    "MeshSource {{\n    kind: {},\n    dims: vec4({:.3}, {:.3}, {:.3}, {:.3}),\n    path: \"{}\",\n}}",
                    ms.kind,
                    ms.dims[0],
                    ms.dims[1],
                    ms.dims[2],
                    ms.dims[3],
                    escape_kratu_str(ms.path.as_str()),
                );
            }
        }
        "LightParams" => {
            if let Some(lp) = world.get::<LightParams>(entity) {
                return format!(
                    "LightParams {{\n    color: vec4({:.3}, {:.3}, {:.3}, {:.3}),\n    intensity: {:.2},\n    range: {:.2},\n    shadows_enabled: {},\n    kind: {},\n}}",
                    lp.color[0],
                    lp.color[1],
                    lp.color[2],
                    lp.color[3],
                    lp.intensity,
                    lp.range,
                    lp.shadows_enabled,
                    lp.kind,
                );
            }
        }
        "CameraParams" => {
            if let Some(cp) = world.get::<CameraParams>(entity) {
                return format!(
                    "CameraParams {{\n    clear_color: vec4({:.3}, {:.3}, {:.3}, {:.3}),\n    fov_deg: {:.2},\n    near: {:.4},\n    far: {:.2},\n    active: {},\n}}",
                    cp.clear_color[0],
                    cp.clear_color[1],
                    cp.clear_color[2],
                    cp.clear_color[3],
                    cp.fov_deg,
                    cp.near,
                    cp.far,
                    cp.active,
                );
            }
        }
        _ => {}
    }

    let Some(meta) = world.kalpa_types().iter().find(|m| m.handle == handle) else {
        return format!("// {comp_name}");
    };
    if meta.is_tag {
        return meta.name.clone();
    }
    let mut bytes = Vec::new();
    if world
        .read_pod_component_into(entity, handle, &mut bytes)
        .is_none()
    {
        return format!("// {comp_name} (unavailable)");
    }
    let mut out = format!("{} {{\n", meta.name);
    for f in &meta.fields {
        let val_str = format_field_kratu(f, &bytes);
        out.push_str(&format!("    {}: {val_str},\n", f.name));
    }
    out.push('}');
    out
}

fn format_field_kratu(f: &KalpaFieldMeta, bytes: &[u8]) -> String {
    let off = f.offset as usize;
    match f.type_tag {
        FIELD_TYPE_BOOL => format!("{}", read_u8(bytes, off).is_some_and(|b| b != 0)),
        FIELD_TYPE_U8 => format!("{}", read_u8(bytes, off).unwrap_or(0)),
        FIELD_TYPE_I8 => format!("{}", read_i8(bytes, off).unwrap_or(0)),
        FIELD_TYPE_U16 => format!("{}", read_u16(bytes, off).unwrap_or(0)),
        FIELD_TYPE_I16 => format!("{}", read_i16(bytes, off).unwrap_or(0)),
        FIELD_TYPE_U32 => format!("{}", read_u32(bytes, off).unwrap_or(0)),
        FIELD_TYPE_I32 => format!("{}", read_i32(bytes, off).unwrap_or(0)),
        FIELD_TYPE_U64 => format!("{}", read_u64(bytes, off).unwrap_or(0)),
        FIELD_TYPE_I64 => format!("{}", read_i64(bytes, off).unwrap_or(0)),
        FIELD_TYPE_F32 => format!("{:.4}", read_f32(bytes, off).unwrap_or(0.0)),
        FIELD_TYPE_F64 => format!("{:.4}", read_f64(bytes, off).unwrap_or(0.0)),
        FIELD_TYPE_VEC2 => format!(
            "vec2({:.3}, {:.3})",
            read_f32(bytes, off).unwrap_or(0.0),
            read_f32(bytes, off + 4).unwrap_or(0.0)
        ),
        FIELD_TYPE_VEC3 => format!(
            "vec3({:.3}, {:.3}, {:.3})",
            read_f32(bytes, off).unwrap_or(0.0),
            read_f32(bytes, off + 4).unwrap_or(0.0),
            read_f32(bytes, off + 8).unwrap_or(0.0)
        ),
        FIELD_TYPE_VEC4 => format!(
            "vec4({:.3}, {:.3}, {:.3}, {:.3})",
            read_f32(bytes, off).unwrap_or(0.0),
            read_f32(bytes, off + 4).unwrap_or(0.0),
            read_f32(bytes, off + 8).unwrap_or(0.0),
            read_f32(bytes, off + 12).unwrap_or(0.0)
        ),
        FIELD_TYPE_QUAT => format!(
            "quat({:.4}, {:.4}, {:.4}, {:.4})",
            read_f32(bytes, off).unwrap_or(0.0),
            read_f32(bytes, off + 4).unwrap_or(0.0),
            read_f32(bytes, off + 8).unwrap_or(0.0),
            read_f32(bytes, off + 12).unwrap_or(1.0)
        ),
        FIELD_TYPE_INLINE_STR => {
            format!(
                "\"{}\"",
                escape_kratu_str(&read_inline_str(bytes, off, f.size as usize))
            )
        }
        FIELD_TYPE_ENUM => {
            let disc = read_u32(bytes, off).unwrap_or(0);
            if let Some(variant) = f.enum_variants.get(disc as usize) {
                variant.clone()
            } else {
                format!("{disc}")
            }
        }
        FIELD_TYPE_ENTITY => format!("/* entity({}) */", read_u64(bytes, off).unwrap_or(0)),
        FIELD_TYPE_OPTION if is_option_entity_field(f) => {
            let bits = read_u64(bytes, off).unwrap_or(0);
            if bits == 0 {
                "None".to_owned()
            } else {
                format!("/* Some(entity({bits})) */ None")
            }
        }
        _ => format!("/* {} B */", f.size),
    }
}

fn escape_kratu_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn read_u8(bytes: &[u8], off: usize) -> Option<u8> {
    bytes.get(off).copied()
}

fn read_i8(bytes: &[u8], off: usize) -> Option<i8> {
    bytes.get(off).map(|&b| b as i8)
}

fn read_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes(s.try_into().ok()?))
}

fn read_i16(bytes: &[u8], off: usize) -> Option<i16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(i16::from_le_bytes(s.try_into().ok()?))
}

fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes(s.try_into().ok()?))
}

fn read_i32(bytes: &[u8], off: usize) -> Option<i32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(i32::from_le_bytes(s.try_into().ok()?))
}

fn read_u64(bytes: &[u8], off: usize) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes(s.try_into().ok()?))
}

fn read_i64(bytes: &[u8], off: usize) -> Option<i64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(i64::from_le_bytes(s.try_into().ok()?))
}

fn read_f32(bytes: &[u8], off: usize) -> Option<f32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(f32::from_le_bytes(s.try_into().ok()?))
}

fn read_f64(bytes: &[u8], off: usize) -> Option<f64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(f64::from_le_bytes(s.try_into().ok()?))
}

fn write_u8(bytes: &mut [u8], off: usize, v: u8) {
    if let Some(dst) = bytes.get_mut(off) {
        *dst = v;
    }
}

fn write_i8(bytes: &mut [u8], off: usize, v: i8) {
    write_u8(bytes, off, v as u8);
}

fn write_u16(bytes: &mut [u8], off: usize, v: u16) {
    if let Some(dst) = bytes.get_mut(off..off + 2) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_i16(bytes: &mut [u8], off: usize, v: i16) {
    write_u16(bytes, off, v as u16);
}

fn write_u32(bytes: &mut [u8], off: usize, v: u32) {
    if let Some(dst) = bytes.get_mut(off..off + 4) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_i32(bytes: &mut [u8], off: usize, v: i32) {
    write_u32(bytes, off, v as u32);
}

fn write_u64(bytes: &mut [u8], off: usize, v: u64) {
    if let Some(dst) = bytes.get_mut(off..off + 8) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_i64(bytes: &mut [u8], off: usize, v: i64) {
    write_u64(bytes, off, v as u64);
}

fn write_f32(bytes: &mut [u8], off: usize, v: f32) {
    if let Some(dst) = bytes.get_mut(off..off + 4) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_f64(bytes: &mut [u8], off: usize, v: f64) {
    if let Some(dst) = bytes.get_mut(off..off + 8) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn read_inline_str(bytes: &[u8], off: usize, size: usize) -> String {
    let cap = size.saturating_sub(4);
    let len = read_u32(bytes, off).unwrap_or(0) as usize;
    let clamped = len.min(cap);
    let Some(slice) = bytes.get(off + 4..off + 4 + clamped) else {
        return String::new();
    };
    match std::str::from_utf8(slice) {
        Ok(s) => s.to_owned(),
        Err(err) => std::str::from_utf8(&slice[..err.valid_up_to()])
            .unwrap_or("")
            .to_owned(),
    }
}

fn write_inline_str(bytes: &mut [u8], off: usize, size: usize, s: &str) {
    let cap = size.saturating_sub(4);
    let mut end = s.len().min(cap);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    write_u32(bytes, off, end as u32);
    if let Some(buf) = bytes.get_mut(off + 4..off + 4 + cap) {
        buf.fill(0);
        buf[..end].copy_from_slice(&s.as_bytes()[..end]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VedPlugin;
    use bevy::time::TimeUpdateStrategy;
    use kalpa_runtime::{DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt};
    use std::time::Duration;

    #[test]
    fn fnv1a_64_and_asset_slot_index_are_deterministic() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"Option<Entity>"), OPTION_ENTITY_HASH);
        assert_ne!(fnv1a_64(b"Option<Entity>"), fnv1a_64(b"Entity"));

        assert_eq!(AssetSlot::VertShader.index(), 0);
        assert_eq!(AssetSlot::FragShader.index(), 1);
        assert_eq!(AssetSlot::Tex(0).index(), 2);
        assert_eq!(AssetSlot::Tex(1).index(), 3);
        assert_eq!(AssetSlot::Tex(2).index(), 4);
        assert_eq!(AssetSlot::Tex(3).index(), 5);
        assert_eq!(AssetSlot::MeshPath.index(), 6);
    }

    #[test]
    fn inspector_euler_cache_continuous_roundtrip_and_gimbal_boundaries() {
        let mut cache = InspectorEulerCache::default();
        let e1 = Entity::from_raw_u32(10).expect("entity 10");
        let e2 = Entity::from_raw_u32(11).expect("entity 11");

        // Regular angles round-trip cleanly.
        let q_std = Quat::from_euler(
            EulerRot::YXZ,
            (-35.0_f32).to_radians(),
            22.5_f32.to_radians(),
            14.0_f32.to_radians(),
        );
        let deg_std = cache.ensure_for(e1, q_std);
        assert!((deg_std[0] - 22.5).abs() < 1e-2);
        assert!((deg_std[1] - (-35.0)).abs() < 1e-2);
        assert!((deg_std[2] - 14.0).abs() < 1e-2);
        assert!(cache.to_quat().dot(q_std).abs() > 0.9999);

        // Gimbal boundaries: ±89° and ±90° pitch.
        for pitch_deg in [89.0_f32, -89.0_f32, 90.0_f32, -90.0_f32] {
            let q = Quat::from_euler(
                EulerRot::YXZ,
                30.0_f32.to_radians(),
                pitch_deg.to_radians(),
                15.0_f32.to_radians(),
            );
            cache.sync_from_quat(e1, q);
            let rebuilt = cache.to_quat();
            assert!(
                rebuilt.dot(q).abs() > 0.999,
                "gimbal boundary {pitch_deg} failed roundtrip: q={q:?}, rebuilt={rebuilt:?}"
            );
        }

        // Cache preserves scrubbed Euler values past ±90° when quaternion matches last_quat.
        cache.euler_deg = [95.0, 40.0, -10.0];
        let q_past = cache.to_quat();
        cache.last_quat = q_past;
        let preserved = cache.ensure_for(e1, q_past);
        assert_eq!(preserved, [95.0, 40.0, -10.0]);

        // Switching entity forces resync from the new entity's quaternion.
        let deg_e2 = cache.ensure_for(e2, Quat::IDENTITY);
        assert_eq!(deg_e2, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn picker_o_archetypes_grouping_filtering_and_row_cap() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, KalpaPlugin::default()));
        app.update();

        // Spawn named parent + child hierarchy.
        let parent = app
            .world_mut()
            .spawn((
                EntityName(InlineStr::<64>::from_str_trunc("AlphaRoot")),
                Transform::default(),
            ))
            .id();
        let _child = app
            .world_mut()
            .spawn((
                EntityName(InlineStr::<64>::from_str_trunc("BetaChild")),
                Transform::default(),
                ChildOf(parent),
            ))
            .id();

        // Spawn 120 unnamed entities in archetype A (Transform + SurfaceParams)
        // and 5 unnamed entities in archetype B (Transform + LightParams)
        // and 1 singleton unnamed entity in archetype C (Transform + CameraParams).
        let mut arch_a_ent = Entity::PLACEHOLDER;
        for _ in 0..120 {
            arch_a_ent = app
                .world_mut()
                .spawn((Transform::default(), SurfaceParams::default()))
                .id();
        }
        for _ in 0..5 {
            app.world_mut()
                .spawn((Transform::default(), LightParams::default()));
        }
        app.world_mut()
            .spawn((Transform::default(), CameraParams::default()));

        let arch_a_idx = app
            .world()
            .get_entity(arch_a_ent)
            .expect("arch a entity")
            .archetype()
            .id()
            .index();

        // 1. Default collapsed: multi-entity unnamed groups stay folded (empty sample_entities);
        // singleton unnamed group populates its 1 entity.
        let empty = HashSet::new();
        let data = collect_picker_data(app.world(), "", &empty);
        assert_eq!(data.named_rows.len(), 2);
        assert_eq!(data.named_rows[0].0.name, "AlphaRoot");
        assert_eq!(data.named_rows[0].1, 0);
        assert_eq!(data.named_rows[1].0.name, "BetaChild");
        assert_eq!(data.named_rows[1].1, 1);

        let group_a = data
            .unnamed_groups
            .iter()
            .find(|g| g.arch_idx == arch_a_idx)
            .expect("group A");
        assert_eq!(group_a.count, 120);
        assert!(group_a.sample_entities.is_empty());

        let singleton = data
            .unnamed_groups
            .iter()
            .find(|g| g.count == 1)
            .expect("singleton group");
        assert_eq!(singleton.sample_entities.len(), 1);

        // 2. Expanded group A caps sample_entities at PICKER_ROW_CAP (100).
        let mut expanded = HashSet::new();
        expanded.insert(arch_a_idx);
        let data_exp = collect_picker_data(app.world(), "", &expanded);
        let group_a_exp = data_exp
            .unnamed_groups
            .iter()
            .find(|g| g.arch_idx == arch_a_idx)
            .expect("expanded group A");
        assert_eq!(group_a_exp.sample_entities.len(), PICKER_ROW_CAP);

        // 3. Filtering by component name or entity name narrows groups & rows.
        let light_filtered = collect_picker_data(app.world(), "LightParams", &empty);
        assert!(light_filtered.named_rows.is_empty());
        assert_eq!(light_filtered.unnamed_groups.len(), 1);
        assert_eq!(light_filtered.unnamed_groups[0].count, 5);

        let child_filtered = collect_picker_data(app.world(), "betachild", &empty);
        assert_eq!(child_filtered.named_rows.len(), 1);
        assert_eq!(child_filtered.named_rows[0].0.name, "BetaChild");

        // 4. Named PICKER_ROW_CAP (100) caps named_rows and tracks omitted_count.
        for i in 0..115 {
            app.world_mut().spawn((
                EntityName(InlineStr::<64>::from_str_trunc(&format!("Extra_{i:03}"))),
                Transform::default(),
            ));
        }
        let capped = collect_picker_data(app.world(), "", &empty);
        assert_eq!(capped.named_rows.len(), PICKER_ROW_CAP);
        assert!(capped.omitted_count >= 17);
    }

    #[test]
    fn headless_entity_selection_and_pod_inspector_mounting() {
        let mut app = crate::new_headless_ved_app(VedPlugin {
            start_open: true,
            ..Default::default()
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            110,
        )));

        let kratu_src = r#"
module ved::entity_test;
extern component EntityName, Transform, SurfaceParams, SurfaceAssets, ShaderUniforms, MeshSource, LightParams, CameraParams;
enum Mode { Idle, Active }
component PodTest {
    hp: i32 = 42,
    speed: f32 = 3.5,
    alive: bool = true,
    label: InlineStr<16> = "hero",
    mode: Mode = Mode::Active,
    target: Option<Entity> = None,
}
sys spawn_hero {
    spawn {
        EntityName("HeroBox"),
        Transform { translation: vec3(1.0, 2.0, 3.0) },
        SurfaceParams {},
        SurfaceAssets {},
        ShaderUniforms {},
        MeshSource {},
        LightParams {},
        CameraParams {},
        PodTest {},
    };
}
schedule Startup { spawn_hero }
"#;
        app.world_mut()
            .reload_kratu_source(kratu_src, "entity_test.kratu", DEFAULT_MOD_HEAP_LIMIT)
            .expect("load kratu test module");
        app.update();

        let types = app.world().kalpa_types().to_vec();
        let pod_meta = types
            .iter()
            .find(|t| t.name == "PodTest")
            .expect("PodTest registered")
            .clone();

        let ent = {
            let mut q = app.world_mut().query::<(Entity, &EntityName)>();
            q.iter(app.world())
                .find(|(_, name)| name.0.as_str() == "HeroBox")
                .map(|(e, _)| e)
                .expect("HeroBox spawned by Startup")
        };
        app.world_mut()
            .entity_mut(ent)
            .insert(GlobalTransform::from(Transform::from_xyz(1.0, 2.0, 3.0)));

        app.world_mut().resource_mut::<VedState>().selected = Some(ent);
        app.update();

        assert_eq!(
            app.world().resource::<VedActiveTabTracker>().mounted_tab,
            Some(VedTab::Entity)
        );
        let mut cards_q = app.world_mut().query::<&CompLiveCard>();
        assert!(
            cards_q.iter(app.world()).count() >= 9,
            "expected built-in + custom component cards"
        );
        let mut bindings_q = app.world_mut().query::<&InspectorBinding>();
        assert!(bindings_q.iter(app.world()).count() > 10);

        // Mutate Transform::translation and step 110ms so 10 Hz sync updates NumberInputValue.
        app.world_mut()
            .get_mut::<Transform>(ent)
            .expect("transform")
            .translation
            .x = 9.25;
        app.update();

        let mut synced_x = None;
        let mut q_num = app
            .world_mut()
            .query::<(&InspectorBinding, &NumberInputValue)>();
        for (b, v) in q_num.iter(app.world()) {
            if b.entity == ent && b.target == PodTarget::TransformPos(0) {
                synced_x = Some(*v);
            }
        }
        assert_eq!(synced_x, Some(NumberInputValue::F32(9.25)));

        // Verify Copy as .kratu formatting and direct target writebacks.
        let kratu_tf = format_component_as_kratu(app.world(), ent, pod_meta.handle, "Transform");
        assert!(kratu_tf.contains("9.250"));
        let kratu_pod = format_component_as_kratu(app.world(), ent, pod_meta.handle, "PodTest");
        assert!(kratu_pod.contains("PodTest") && kratu_pod.contains("hero"));

        apply_f32_target(
            app.world_mut(),
            InspectorBinding {
                entity: ent,
                target: PodTarget::TransformPos(1),
            },
            7.5,
        );
        assert_eq!(
            app.world().get::<Transform>(ent).expect("tf").translation.y,
            7.5
        );
        assert!(apply_text_target(
            app.world_mut(),
            ent,
            PodTarget::EntityNameStr,
            "RenamedHero"
        ));
        assert_eq!(
            app.world().get::<EntityName>(ent).expect("name").0.as_str(),
            "RenamedHero"
        );
    }
}
