#![forbid(unsafe_code)]
//! `Systems` and `World` tabs: Loaded `.kratu` Modules, `ScheduleControl`, `Resources`, and `DynamicStates`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bevy::feathers::controls::{
    FeathersCheckbox, FeathersNumberInput, FeathersSelect, FeathersTextInput,
    FeathersTextInputContainer, HardLimit, NumberInputPrecision, NumberInputStep, NumberInputValue,
    OptionIndex, list_rows_from_strings,
};
use bevy::feathers::rounded_corners::RoundedCorners;
use bevy::feathers::tokens;
use bevy::input_focus::InputFocus;
use bevy::picking::hover::Hovered;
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
    DynamicStateInfo, DynamicStates, FrameTime, InputSnapshot, KalpaFieldMeta, KalpaInspectorExt,
    KalpaRegistryRevision, KalpaTypeMeta, KalpaWorldExt, KratuAssetRegistry, KratuAssetStatus,
    ModId, OncePhase, ScheduleControl, reload_kratu_assets,
};

use crate::overlay::{VedActiveTabTracker, VedDrawerBody, clear_drawer_body, show_toast, ved_font};
use crate::{VedState, VedTab, VedTelemetry, copy_to_clipboard, open_in_external_editor_in, theme};

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    hash
}

const OPTION_ENTITY_TYPE_HASH: u64 = fnv1a_64(b"Option<Entity>");

const CANONICAL_SCHEDULES: &[&str] = &[
    "Startup",
    "PreUpdate",
    "FixedUpdate",
    "Update",
    "PostUpdate",
    "Last",
    "OnEnter",
    "OnExit",
];

/// Registers `Systems` and `World` tab mounting and `10 Hz` live sync systems.
pub(crate) fn register(app: &mut App) {
    app.add_systems(
        Update,
        (
            ved_mount_systems_world_tabs,
            ved_sync_pod_text_inputs,
            ved_refresh_systems_world_10hz,
        )
            .chain(),
    );
}

#[derive(Component)]
struct SystemTimingText {
    schedule_name: String,
    last_duration_us: Arc<AtomicU64>,
    peak_duration_us: Arc<AtomicU64>,
    ema_us: f64,
    initialized: bool,
}

#[derive(Component)]
struct FrameTimeTelemetryText;

#[derive(Component)]
struct InputSnapshotTelemetryText;

#[derive(Component)]
struct WorldStatsFooterText;

#[derive(Component)]
struct StateVariantButton {
    state_handle: HandleId,
    variant_index: u32,
    is_substate: bool,
}

#[derive(Component)]
struct StateVariantButtonText;

#[derive(Component)]
struct PodScalarNumberWidget {
    res_handle: HandleId,
    offset: u32,
    type_tag: u32,
}

#[derive(Component)]
struct PodVecLaneWidget {
    res_handle: HandleId,
    offset: u32,
    lane: u32,
    is_quat: bool,
}

#[derive(Component)]
struct PodBoolCheckboxWidget {
    res_handle: HandleId,
    offset: u32,
}

#[derive(Component)]
struct PodEnumSelectWidget {
    res_handle: HandleId,
    offset: u32,
    last_variant: u8,
}

#[derive(Component)]
struct PodInlineStrWidget {
    res_handle: HandleId,
    offset: u32,
    capacity: usize,
    last_synced: String,
}

#[derive(Component)]
struct PodOptionEntityLabel {
    res_handle: HandleId,
    offset: u32,
}

#[derive(Component)]
struct PodEntityLabel {
    res_handle: HandleId,
    offset: u32,
}

#[derive(Default)]
struct TabMountCache {
    last_rev: u64,
    was_open: bool,
}

/// Mounts or rebuilds the retained UI tree inside [`VedDrawerBody`] for `Systems` or `World`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_mount_systems_world_tabs(
    state: Res<VedState>,
    mut tracker: ResMut<VedActiveTabTracker>,
    rev: Option<Res<KalpaRegistryRevision>>,
    asset_reg: Option<Res<KratuAssetRegistry>>,
    mut cache: Local<TabMountCache>,
    drawer_q: Query<(Entity, Option<&Children>), With<VedDrawerBody>>,
    mut commands: Commands,
) {
    let tab = state.active_tab;
    if !state.open || (tab != VedTab::Systems && tab != VedTab::World) {
        cache.was_open = state.open;
        return;
    }

    let cur_rev = rev.as_ref().map_or(0, |r| r.0);
    let asset_changed =
        tab == VedTab::Systems && asset_reg.as_ref().is_some_and(DetectChanges::is_changed);
    let reopened = state.open && !cache.was_open;
    cache.was_open = state.open;

    let needs_rebuild =
        tracker.mounted_tab != Some(tab) || cache.last_rev != cur_rev || asset_changed || reopened;
    if !needs_rebuild {
        return;
    }

    let Ok((body, children)) = drawer_q.single() else {
        return;
    };

    clear_drawer_body(&mut commands, body, children);
    tracker.mounted_tab = Some(tab);
    cache.last_rev = cur_rev;

    commands.queue(move |world: &mut World| {
        if world.get_entity(body).is_err() {
            return;
        }
        match tab {
            VedTab::Systems => mount_systems_tab(world, body),
            VedTab::World => mount_world_tab(world, body),
            VedTab::Entity => {}
        }
    });
}

// ============================================================================
// Systems Tab
// ============================================================================

struct LoadedModuleRow {
    path: String,
    compile_ms: Option<f64>,
    lkg_active: bool,
    loc: Option<(u32, u32)>,
    err_msg: String,
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn mount_systems_tab(world: &mut World, body: Entity) {
    let mut modules: Vec<LoadedModuleRow> = Vec::new();
    let mut mod_stems: HashMap<ModId, String> = HashMap::new();

    if let Some(reg) = world.get_resource::<KratuAssetRegistry>() {
        for (_id, path, status) in reg.statuses() {
            match status {
                KratuAssetStatus::Loaded { compile_ms, mod_id } => {
                    let stem = file_stem_label(path);
                    mod_stems.insert(*mod_id, stem);
                    modules.push(LoadedModuleRow {
                        path: path.to_owned(),
                        compile_ms: Some(*compile_ms),
                        lkg_active: false,
                        loc: None,
                        err_msg: String::new(),
                    });
                }
                KratuAssetStatus::Failed {
                    lkg_active,
                    diagnostics,
                } => {
                    let diag = diagnostics.first();
                    let loc = diag.and_then(|d| d.line.map(|l| (l, d.col.unwrap_or(1))));
                    let msg = diag.map_or_else(String::new, |d| d.message.clone());
                    modules.push(LoadedModuleRow {
                        path: path.to_owned(),
                        compile_ms: None,
                        lkg_active: *lkg_active,
                        loc,
                        err_msg: msg,
                    });
                }
            }
        }
    }
    modules.sort_by(|a, b| a.path.cmp(&b.path));

    // 1. Loaded `.kratu` Modules Card
    let mod_card = spawn_card(world, body);
    let mod_header = spawn_row(world, mod_card, JustifyContent::SpaceBetween);
    world.spawn((
        ChildOf(mod_header),
        Text::new("Loaded .kratu Modules"),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));
    spawn_action_button(world, mod_header, "Reload", theme::ACCENT_BLUE).observe(
        |_ev: On<Activate>, mut commands: Commands| {
            commands.queue(|w: &mut World| reload_kratu_assets(w));
        },
    );

    if modules.is_empty() {
        world.spawn((
            ChildOf(mod_card),
            Text::new("No .kratu modules loaded"),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        ));
    } else {
        for m in modules {
            let row = world
                .spawn((
                    ChildOf(mod_card),
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: px(3),
                        padding: UiRect::all(px(6)),
                        border_radius: BorderRadius::all(px(4)),
                        width: percent(100),
                        ..Default::default()
                    },
                    BackgroundColor(theme::BG_FIELD),
                ))
                .id();

            world.spawn((
                ChildOf(row),
                Text::new(m.path.clone()),
                ved_font(11.0),
                TextColor(theme::TEXT_PRIMARY),
            ));

            let meta_row = spawn_row(world, row, JustifyContent::SpaceBetween);
            let (badge_text, badge_color) = match m.compile_ms {
                Some(ms) => (format!("Loaded · {ms:.1} ms"), theme::ACCENT_GREEN),
                None if m.lkg_active => ("LKG Active".to_owned(), theme::ACCENT_RED),
                None => ("Load Failed".to_owned(), theme::ACCENT_RED),
            };
            world.spawn((
                ChildOf(meta_row),
                Text::new(badge_text),
                ved_font(10.5),
                TextColor(badge_color),
            ));

            let open_path = m.path;
            let open_line = m.loc.map(|(l, _)| l);
            let open_col = m.loc.map(|(_, c)| c);
            spawn_action_button(world, meta_row, "Open", theme::BG_SURFACE).observe(
                move |_ev: On<Activate>, state: Res<VedState>| {
                    open_in_external_editor_in(
                        state.external_editor.as_deref(),
                        state.assets_root.as_deref(),
                        &open_path,
                        open_line,
                        open_col,
                    );
                },
            );

            if !m.err_msg.is_empty() {
                world.spawn((
                    ChildOf(row),
                    Text::new(m.err_msg),
                    ved_font(10.0),
                    TextColor(theme::ACCENT_RED),
                ));
            }
        }
    }

    // 2. Kalpa Dynamic Systems (`ScheduleControl`)
    let sys_card = spawn_card(world, body);
    world.spawn((
        ChildOf(sys_card),
        Text::new("Kalpa Dynamic Systems"),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));

    let entries = world
        .get_resource::<ScheduleControl>()
        .map_or_else(Vec::new, |sc| sc.entries.clone());

    if entries.is_empty() {
        world.spawn((
            ChildOf(sys_card),
            Text::new("No dynamic systems registered"),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        ));
    } else {
        let mut ordered_schedules: Vec<String> = Vec::new();
        for &sched in CANONICAL_SCHEDULES {
            if entries.iter().any(|e| e.schedule_name == sched) {
                ordered_schedules.push(sched.to_owned());
            }
        }
        for e in &entries {
            if !ordered_schedules.iter().any(|s| s == &e.schedule_name) {
                ordered_schedules.push(e.schedule_name.clone());
            }
        }

        for sched_name in ordered_schedules {
            world.spawn((
                ChildOf(sys_card),
                Node {
                    margin: UiRect::top(px(4)),
                    ..Default::default()
                },
                Text::new(sched_name.clone()),
                ved_font(10.5),
                TextColor(theme::ACCENT_BLUE),
            ));

            for entry in entries.iter().filter(|e| e.schedule_name == sched_name) {
                spawn_dynamic_system_row(
                    world,
                    sys_card,
                    mod_stems.get(&entry.mod_id).map(String::as_str),
                    entry,
                );
            }
        }
    }

    // 3. One-Shot (`once`) Systems
    let once_systems = world.list_once_systems();
    let once_card = spawn_card(world, body);
    let once_header = spawn_row(world, once_card, JustifyContent::SpaceBetween);
    world.spawn((
        ChildOf(once_header),
        Text::new("Once Systems"),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));
    spawn_action_button(world, once_header, "Run Once ⚡", theme::ACCENT_BLUE).observe(
        |_ev: On<Activate>, mut commands: Commands| {
            commands.queue(|w: &mut World| {
                let _ = w.trigger_once_systems();
            });
        },
    );

    if once_systems.is_empty() {
        world.spawn((
            ChildOf(once_card),
            Text::new("No once systems registered"),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        ));
    } else {
        for once in once_systems {
            let phase_tag = match once.phase {
                OncePhase::Pre => "Pre",
                OncePhase::Post => "Post",
            };
            let row = spawn_row(world, once_card, JustifyContent::SpaceBetween);
            world.spawn((
                ChildOf(row),
                Text::new(format!("{}::{}", once.mod_name, once.name)),
                ved_font(11.0),
                TextColor(theme::TEXT_PRIMARY),
            ));
            world.spawn((
                ChildOf(row),
                Text::new(format!("{} · {phase_tag}", once.schedule_name)),
                ved_font(10.0),
                TextColor(theme::TEXT_MUTED),
            ));
        }
    }
}

fn spawn_dynamic_system_row(
    world: &mut World,
    parent: Entity,
    mod_stem: Option<&str>,
    entry: &kalpa_runtime::SystemControlEntry,
) {
    let row = world
        .spawn((
            ChildOf(parent),
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                column_gap: px(6),
                padding: UiRect::axes(px(6), px(4)),
                border_radius: BorderRadius::all(px(4)),
                width: percent(100),
                ..Default::default()
            },
            BackgroundColor(theme::BG_FIELD),
        ))
        .id();

    let left = world
        .spawn((
            ChildOf(row),
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(6),
                flex_grow: 1.0,
                min_width: px(0),
                overflow: Overflow::clip(),
                ..Default::default()
            },
        ))
        .id();

    let is_enabled = entry.enabled.load(Ordering::Relaxed);
    let display_name = match mod_stem {
        Some(stem) if !entry.name.contains("::") => format!("{stem}::{}", entry.name),
        _ => entry.name.clone(),
    };
    let toggle_flag = Arc::clone(&entry.enabled);
    let mut cb = world.queue_spawn_scene(bsn! { @FeathersCheckbox });
    cb.insert(ChildOf(left));
    if is_enabled {
        cb.insert(Checked);
    }
    cb.observe(checkbox_self_update);
    cb.observe(move |ev: On<ValueChange<bool>>| {
        toggle_flag.store(ev.value, Ordering::Relaxed);
    });

    world.spawn((
        ChildOf(left),
        Text::new(display_name),
        ved_font(11.0),
        TextColor(theme::TEXT_PRIMARY),
    ));

    let last_us = entry.last_duration_us.load(Ordering::Relaxed);
    let peak_us = entry.peak_duration_us.load(Ordering::Relaxed);
    let timing_label = if entry.schedule_name == "Startup" {
        "Ran on Load".to_owned()
    } else {
        format!("{last_us:.1} µs (pk {peak_us})")
    };

    world.spawn((
        ChildOf(row),
        SystemTimingText {
            schedule_name: entry.schedule_name.clone(),
            last_duration_us: Arc::clone(&entry.last_duration_us),
            peak_duration_us: Arc::clone(&entry.peak_duration_us),
            ema_us: last_us as f64,
            initialized: last_us > 0,
        },
        Text::new(timing_label),
        ved_font(10.0),
        TextColor(theme::TEXT_MUTED),
    ));
}

// ============================================================================
// World Tab
// ============================================================================

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn mount_world_tab(world: &mut World, body: Entity) {
    let types: Vec<KalpaTypeMeta> = world
        .kalpa_types()
        .iter()
        .filter(|t| t.is_resource && t.name != "TransformLayout")
        .cloned()
        .collect();

    // 1. Telemetry summary resources (`FrameTime`, `InputSnapshot`)
    let has_frame_time = types.iter().any(|t| t.name == "FrameTime");
    let has_input_snap = types.iter().any(|t| t.name == "InputSnapshot");
    if has_frame_time || has_input_snap {
        let tel_card = spawn_card(world, body);
        world.spawn((
            ChildOf(tel_card),
            Text::new("Host Telemetry"),
            ved_font(12.0),
            TextColor(theme::TEXT_PRIMARY),
        ));

        if has_frame_time {
            let text = world
                .get_resource::<FrameTime>()
                .map_or_else(|| "FrameTime: unavailable".to_owned(), format_frame_time);
            world.spawn((
                ChildOf(tel_card),
                FrameTimeTelemetryText,
                Text::new(text),
                ved_font(10.5),
                TextColor(theme::TEXT_MUTED),
            ));
        }
        if has_input_snap {
            let text = world.get_resource::<InputSnapshot>().map_or_else(
                || "InputSnapshot: unavailable".to_owned(),
                format_input_snapshot,
            );
            world.spawn((
                ChildOf(tel_card),
                InputSnapshotTelemetryText,
                Text::new(text),
                ved_font(10.5),
                TextColor(theme::TEXT_MUTED),
            ));
        }
    }

    // 2. Custom POD Resources
    let custom_resources: Vec<KalpaTypeMeta> = types
        .into_iter()
        .filter(|t| t.name != "FrameTime" && t.name != "InputSnapshot")
        .collect();

    let mut read_buf = Vec::new();
    for res_meta in custom_resources {
        spawn_pod_resource_card(world, body, &res_meta, &mut read_buf);
    }

    // 3. `DynamicStates` & Substates Switcher
    let states = world.list_dynamic_states();
    let states_card = spawn_card(world, body);
    world.spawn((
        ChildOf(states_card),
        Text::new("DynamicStates"),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));

    if states.is_empty() {
        world.spawn((
            ChildOf(states_card),
            Text::new("No dynamic states registered"),
            ved_font(11.0),
            TextColor(theme::TEXT_MUTED),
        ));
    } else {
        let ordered = order_states_hierarchy(&states);
        let name_by_handle: HashMap<HandleId, &DynamicStateInfo> =
            states.iter().map(|s| (s.handle, s)).collect();
        for (st, depth) in ordered {
            spawn_dynamic_state_group(world, states_card, st, depth, &name_by_handle);
        }
    }

    // 4. Tiny `10 Hz` Stats Footer
    let footer_text = world.get_resource::<VedTelemetry>().map_or_else(
        || "Entities: 0 · Archetypes: 0 · MatCache: 0".to_owned(),
        format_world_stats,
    );
    world.spawn((
        ChildOf(body),
        WorldStatsFooterText,
        Node {
            padding: UiRect::axes(px(4), px(2)),
            ..Default::default()
        },
        Text::new(footer_text),
        ved_font(10.0),
        TextColor(theme::TEXT_MUTED),
    ));
}

fn spawn_pod_resource_card(
    world: &mut World,
    body: Entity,
    meta: &KalpaTypeMeta,
    buf: &mut Vec<u8>,
) {
    let card = spawn_card(world, body);
    let header = spawn_row(world, card, JustifyContent::SpaceBetween);
    world.spawn((
        ChildOf(header),
        Text::new(meta.name.clone()),
        ved_font(12.0),
        TextColor(theme::TEXT_PRIMARY),
    ));

    let copy_meta = meta.clone();
    spawn_action_button(world, header, "Copy as .kratu", theme::ACCENT_BLUE).observe(
        move |_ev: On<Activate>, mut commands: Commands| {
            let meta_for_copy = copy_meta.clone();
            commands.queue(move |w: &mut World| {
                let mut tmp = Vec::new();
                if !w.read_pod_resource_into(meta_for_copy.handle, &mut tmp) {
                    if let Some(mut state) = w.get_resource_mut::<VedState>() {
                        show_toast(&mut state, format!("{} unavailable", meta_for_copy.name));
                    }
                    return;
                }
                let snippet = format_resource_as_kratu(&meta_for_copy, &tmp);
                let copied = copy_to_clipboard(&snippet);
                if let Some(mut state) = w.get_resource_mut::<VedState>() {
                    if copied {
                        show_toast(
                            &mut state,
                            format!("Copied {} as .kratu", meta_for_copy.name),
                        );
                    } else {
                        state.clipboard_fallback = Some(snippet);
                        show_toast(&mut state, "Clipboard unavailable — opened snippet");
                    }
                }
            });
        },
    );

    if !world.read_pod_resource_into(meta.handle, buf) {
        world.spawn((
            ChildOf(card),
            Text::new("Resource not inserted in World"),
            ved_font(10.5),
            TextColor(theme::TEXT_MUTED),
        ));
        return;
    }

    if meta.fields.is_empty() {
        world.spawn((
            ChildOf(card),
            Text::new(format!("{} B (no fields)", meta.size)),
            ved_font(10.5),
            TextColor(theme::TEXT_MUTED),
        ));
        return;
    }

    for field in &meta.fields {
        spawn_pod_field_editor(world, card, meta.handle, field, buf);
    }
}

fn spawn_pod_field_editor(
    world: &mut World,
    card: Entity,
    res_handle: HandleId,
    field: &KalpaFieldMeta,
    buf: &[u8],
) {
    let off = field.offset as usize;
    let size = field.size as usize;
    if off.saturating_add(size) > buf.len() {
        spawn_readonly_field_row(world, card, &field.name, "out of bounds");
        return;
    }

    match field.type_tag {
        FIELD_TYPE_BOOL => {
            let val = buf.get(off).copied().unwrap_or(0) != 0;
            let row = spawn_field_row(world, card, &field.name);
            let mut cb = world.queue_spawn_scene(bsn! { @FeathersCheckbox });
            cb.insert((
                ChildOf(row),
                PodBoolCheckboxWidget {
                    res_handle,
                    offset: field.offset,
                },
            ));
            if val {
                cb.insert(Checked);
            }
            cb.observe(checkbox_self_update);
            let field_off = field.offset;
            cb.observe(move |ev: On<ValueChange<bool>>, mut commands: Commands| {
                let next = u8::from(ev.value);
                commands.queue(move |w: &mut World| {
                    patch_pod_resource_bytes(w, res_handle, field_off, &[next]);
                });
            });
        }
        FIELD_TYPE_U8..=FIELD_TYPE_I64 => {
            spawn_pod_int_field(world, card, res_handle, field, buf);
        }
        FIELD_TYPE_F32 => {
            let val = read_f32_le(buf, off).unwrap_or(0.0);
            let row = spawn_field_row(world, card, &field.name);
            spawn_scalar_number_input(
                world,
                row,
                res_handle,
                field,
                NumberInputValue::F32(val),
                None,
                3,
                0.05,
            );
        }
        FIELD_TYPE_F64 => {
            let val = read_f64_le(buf, off).unwrap_or(0.0);
            let row = spawn_field_row(world, card, &field.name);
            spawn_scalar_number_input(
                world,
                row,
                res_handle,
                field,
                NumberInputValue::F64(val),
                None,
                4,
                0.05,
            );
        }
        FIELD_TYPE_VEC2 | FIELD_TYPE_VEC3 | FIELD_TYPE_VEC4 => {
            let lanes = match field.type_tag {
                FIELD_TYPE_VEC2 => 2,
                FIELD_TYPE_VEC3 => 3,
                _ => 4,
            };
            spawn_vec_lanes_editor(world, card, res_handle, field, buf, lanes, false);
        }
        FIELD_TYPE_QUAT => {
            spawn_vec_lanes_editor(world, card, res_handle, field, buf, 3, true);
        }
        FIELD_TYPE_INLINE_STR => {
            let capacity = size.saturating_sub(4);
            let text = read_inline_str_at(buf, off, capacity);
            let row = spawn_field_row(world, card, &field.name);
            let container = world
                .queue_spawn_scene(bsn! { @FeathersTextInputContainer })
                .insert((
                    ChildOf(row),
                    Node {
                        flex_grow: 1.0,
                        min_width: px(0),
                        ..Default::default()
                    },
                ))
                .id();
            world
                .queue_spawn_scene(bsn! {
                    @FeathersTextInput {
                        @max_characters: {Some(capacity)},
                    }
                })
                .insert((
                    ChildOf(container),
                    EditableText::new(text.clone()),
                    PodInlineStrWidget {
                        res_handle,
                        offset: field.offset,
                        capacity,
                        last_synced: text,
                    },
                ));
        }
        FIELD_TYPE_ENUM => {
            let disc = buf.get(off).copied().unwrap_or(0);
            if field.enum_variants.is_empty() {
                let row = spawn_field_row(world, card, &field.name);
                spawn_scalar_number_input(
                    world,
                    row,
                    res_handle,
                    field,
                    NumberInputValue::I32(i32::from(disc)),
                    Some(HardLimit::i32(0..=255)),
                    0,
                    1.0,
                );
            } else {
                let row = spawn_field_row(world, card, &field.name);
                let selected =
                    (usize::from(disc) < field.enum_variants.len()).then_some(usize::from(disc));
                let variants = field.enum_variants.clone();
                let field_off = field.offset;
                world
                    .queue_spawn_scene(bsn! {
                        @FeathersSelect {
                            @options: {list_rows_from_strings(variants, selected)},
                            @corners: RoundedCorners::All,
                        }
                    })
                    .insert((
                        ChildOf(row),
                        PodEnumSelectWidget {
                            res_handle,
                            offset: field_off,
                            last_variant: disc,
                        },
                    ))
                    .observe(
                        move |ev: On<ValueChange<Entity>>,
                              q_idx: Query<&OptionIndex>,
                              mut q_sel: Query<&mut PodEnumSelectWidget>,
                              mut commands: Commands| {
                            if let Ok(opt) = q_idx.get(ev.value)
                                && let Ok(idx_u8) = u8::try_from(opt.0)
                            {
                                if let Ok(mut sel_comp) = q_sel.get_mut(ev.source) {
                                    sel_comp.last_variant = idx_u8;
                                }
                                commands.queue(move |w: &mut World| {
                                    patch_pod_resource_bytes(w, res_handle, field_off, &[idx_u8]);
                                });
                            }
                        },
                    );
            }
        }
        FIELD_TYPE_ENTITY => {
            let bits = read_u64_le(buf, off).unwrap_or(0);
            let label = format_entity_bits(bits);
            let row = spawn_field_row(world, card, &field.name);
            let field_off = field.offset;
            spawn_action_button(world, row, &label, theme::BG_FIELD)
                .insert(PodEntityLabel {
                    res_handle,
                    offset: field_off,
                })
                .observe(move |_ev: On<Activate>, mut commands: Commands| {
                    commands.queue(move |w: &mut World| {
                        let mut tmp = Vec::new();
                        if w.read_pod_resource_into(res_handle, &mut tmp)
                            && let Some(cur_bits) = read_u64_le(&tmp, field_off as usize)
                            && let Some(ent) = Entity::try_from_bits(cur_bits)
                            && w.get_entity(ent).is_ok()
                            && let Some(mut state) = w.get_resource_mut::<VedState>()
                        {
                            state.selected = Some(ent);
                        }
                    });
                });
        }
        FIELD_TYPE_OPTION if size == 8 && field.type_hash == OPTION_ENTITY_TYPE_HASH => {
            let bits = read_u64_le(buf, off).unwrap_or(0);
            let row = spawn_field_row(world, card, &field.name);
            let chip_row = spawn_row(world, row, JustifyContent::FlexEnd);
            let field_off = field.offset;
            spawn_action_button(
                world,
                chip_row,
                &format_option_entity_bits(bits),
                theme::BG_FIELD,
            )
            .insert(PodOptionEntityLabel {
                res_handle,
                offset: field_off,
            })
            .observe(move |_ev: On<Activate>, mut commands: Commands| {
                commands.queue(move |w: &mut World| {
                    let mut tmp = Vec::new();
                    if !w.read_pod_resource_into(res_handle, &mut tmp) {
                        return;
                    }
                    let cur_bits = read_u64_le(&tmp, field_off as usize).unwrap_or(0);
                    if cur_bits != 0 {
                        if let Some(ent) = Entity::try_from_bits(cur_bits)
                            && w.get_entity(ent).is_ok()
                            && let Some(mut state) = w.get_resource_mut::<VedState>()
                        {
                            state.selected = Some(ent);
                        }
                    } else if let Some(sel) = w.get_resource::<VedState>().and_then(|s| s.selected)
                    {
                        patch_pod_resource_bytes(
                            w,
                            res_handle,
                            field_off,
                            &sel.to_bits().to_le_bytes(),
                        );
                    }
                });
            });
            spawn_action_button(world, chip_row, "None", theme::BG_SURFACE).observe(
                move |_ev: On<Activate>, mut commands: Commands| {
                    commands.queue(move |w: &mut World| {
                        patch_pod_resource_bytes(w, res_handle, field_off, &0u64.to_le_bytes());
                    });
                },
            );
        }
        FIELD_TYPE_MAT4 => spawn_readonly_field_row(world, card, &field.name, "mat4 (64 B)"),
        FIELD_TYPE_ARRAY => {
            spawn_readonly_field_row(world, card, &field.name, &format!("array ({size} B)"));
        }
        FIELD_TYPE_STRUCT => {
            spawn_readonly_field_row(world, card, &field.name, &format!("struct ({size} B)"));
        }
        FIELD_TYPE_OPTION => {
            spawn_readonly_field_row(world, card, &field.name, &format!("Option ({size} B)"));
        }
        _ => {
            spawn_readonly_field_row(world, card, &field.name, &format!("POD ({size} B)"));
        }
    }
}

fn spawn_pod_int_field(
    world: &mut World,
    card: Entity,
    res_handle: HandleId,
    field: &KalpaFieldMeta,
    buf: &[u8],
) {
    let off = field.offset as usize;
    let (init_val, hard_limit) = match field.type_tag {
        FIELD_TYPE_U8 => (
            NumberInputValue::I32(i32::from(buf.get(off).copied().unwrap_or(0))),
            Some(HardLimit::i32(0..=i32::from(u8::MAX))),
        ),
        FIELD_TYPE_I8 => (
            NumberInputValue::I32(i32::from(buf.get(off).copied().unwrap_or(0) as i8)),
            Some(HardLimit::i32(i32::from(i8::MIN)..=i32::from(i8::MAX))),
        ),
        FIELD_TYPE_U16 => (
            NumberInputValue::I32(i32::from(read_u16_le(buf, off).unwrap_or(0))),
            Some(HardLimit::i32(0..=i32::from(u16::MAX))),
        ),
        FIELD_TYPE_I16 => (
            NumberInputValue::I32(i32::from(read_i16_le(buf, off).unwrap_or(0))),
            Some(HardLimit::i32(i32::from(i16::MIN)..=i32::from(i16::MAX))),
        ),
        FIELD_TYPE_U32 => (
            NumberInputValue::I64(i64::from(read_u32_le(buf, off).unwrap_or(0))),
            Some(HardLimit::i64(0..=i64::from(u32::MAX))),
        ),
        FIELD_TYPE_I32 => (
            NumberInputValue::I32(read_i32_le(buf, off).unwrap_or(0)),
            None,
        ),
        FIELD_TYPE_U64 => {
            let v = read_u64_le(buf, off).unwrap_or(0);
            let clamped = i64::try_from(v).unwrap_or(i64::MAX);
            (
                NumberInputValue::I64(clamped),
                Some(HardLimit::i64(0..=i64::MAX)),
            )
        }
        FIELD_TYPE_I64 => (
            NumberInputValue::I64(read_i64_le(buf, off).unwrap_or(0)),
            None,
        ),
        _ => return,
    };

    let row = spawn_field_row(world, card, &field.name);
    spawn_scalar_number_input(world, row, res_handle, field, init_val, hard_limit, 0, 1.0);
}

#[allow(clippy::too_many_arguments)]
fn spawn_scalar_number_input(
    world: &mut World,
    parent: Entity,
    res_handle: HandleId,
    field: &KalpaFieldMeta,
    init_val: NumberInputValue,
    hard_limit: Option<HardLimit>,
    precision: i32,
    step: f64,
) {
    let field_off = field.offset;
    let type_tag = field.type_tag;
    let mut num = world.queue_spawn_scene(bsn! { @FeathersNumberInput });
    num.insert((
        ChildOf(parent),
        init_val,
        NumberInputPrecision(precision),
        NumberInputStep(step),
        PodScalarNumberWidget {
            res_handle,
            offset: field_off,
            type_tag,
        },
        Node {
            flex_grow: 1.0,
            min_width: px(0),
            ..Default::default()
        },
    ));
    if let Some(limit) = hard_limit {
        num.insert(limit);
    }

    match init_val {
        NumberInputValue::F32(_) => {
            num.observe(
                move |ev: On<ValueChange<f32>>,
                      mut state: ResMut<VedState>,
                      mut commands: Commands| {
                    update_drag_focus(&mut state, ev.source, ev.is_final);
                    commands
                        .entity(ev.source)
                        .insert(NumberInputValue::F32(ev.value));
                    let bytes = ev.value.to_le_bytes();
                    commands.queue(move |w: &mut World| {
                        patch_pod_resource_bytes(w, res_handle, field_off, &bytes);
                    });
                },
            );
        }
        NumberInputValue::F64(_) => {
            num.observe(
                move |ev: On<ValueChange<f64>>,
                      mut state: ResMut<VedState>,
                      mut commands: Commands| {
                    update_drag_focus(&mut state, ev.source, ev.is_final);
                    commands
                        .entity(ev.source)
                        .insert(NumberInputValue::F64(ev.value));
                    let bytes = ev.value.to_le_bytes();
                    commands.queue(move |w: &mut World| {
                        patch_pod_resource_bytes(w, res_handle, field_off, &bytes);
                    });
                },
            );
        }
        NumberInputValue::I32(_) => {
            num.observe(
                move |ev: On<ValueChange<i32>>,
                      mut state: ResMut<VedState>,
                      mut commands: Commands| {
                    update_drag_focus(&mut state, ev.source, ev.is_final);
                    commands
                        .entity(ev.source)
                        .insert(NumberInputValue::I32(ev.value));
                    let val = ev.value;
                    commands.queue(move |w: &mut World| {
                        write_int_to_resource(w, res_handle, field_off, type_tag, i64::from(val));
                    });
                },
            );
        }
        NumberInputValue::I64(_) => {
            num.observe(
                move |ev: On<ValueChange<i64>>,
                      mut state: ResMut<VedState>,
                      mut commands: Commands| {
                    update_drag_focus(&mut state, ev.source, ev.is_final);
                    commands
                        .entity(ev.source)
                        .insert(NumberInputValue::I64(ev.value));
                    let val = ev.value;
                    commands.queue(move |w: &mut World| {
                        write_int_to_resource(w, res_handle, field_off, type_tag, val);
                    });
                },
            );
        }
    }
}

fn spawn_vec_lanes_editor(
    world: &mut World,
    card: Entity,
    res_handle: HandleId,
    field: &KalpaFieldMeta,
    buf: &[u8],
    lanes: usize,
    is_quat: bool,
) {
    let group = world
        .spawn((
            ChildOf(card),
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(3),
                width: percent(100),
                ..Default::default()
            },
        ))
        .id();

    let label = if is_quat {
        format!("{} (deg)", field.name)
    } else {
        field.name.clone()
    };
    world.spawn((
        ChildOf(group),
        Text::new(label),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));

    let row = world
        .spawn((
            ChildOf(group),
            Node {
                flex_direction: FlexDirection::Row,
                column_gap: px(4),
                width: percent(100),
                ..Default::default()
            },
        ))
        .id();

    let off = field.offset as usize;
    let vals: [f32; 4] = if is_quat {
        let q = read_quat_deg(buf, off);
        [q[0], q[1], q[2], 0.0]
    } else {
        [
            read_f32_le(buf, off).unwrap_or(0.0),
            read_f32_le(buf, off + 4).unwrap_or(0.0),
            read_f32_le(buf, off + 8).unwrap_or(0.0),
            read_f32_le(buf, off + 12).unwrap_or(0.0),
        ]
    };

    let lane_meta = [
        ("X", tokens::TEXT_INPUT_X_AXIS),
        ("Y", tokens::TEXT_INPUT_Y_AXIS),
        ("Z", tokens::TEXT_INPUT_Z_AXIS),
        ("W", tokens::TEXT_INPUT_LABEL_BG),
    ];

    for (lane_idx, (axis_label, sigil)) in lane_meta.into_iter().take(lanes).enumerate() {
        let field_off = field.offset;
        let step = if is_quat { 1.0 } else { 0.05 };
        let precision = if is_quat { 1 } else { 3 };
        world
            .queue_spawn_scene(bsn! {
                @FeathersNumberInput {
                    @sigil_color: {sigil},
                    @label_text: {Some(axis_label)},
                }
            })
            .insert((
                ChildOf(row),
                NumberInputValue::F32(vals[lane_idx]),
                NumberInputPrecision(precision),
                NumberInputStep(step),
                PodVecLaneWidget {
                    res_handle,
                    offset: field_off,
                    lane: lane_idx as u32,
                    is_quat,
                },
                Node {
                    flex_grow: 1.0,
                    flex_basis: px(0),
                    min_width: px(0),
                    ..Default::default()
                },
            ))
            .observe(
                move |ev: On<ValueChange<f32>>,
                      mut state: ResMut<VedState>,
                      mut commands: Commands| {
                    update_drag_focus(&mut state, ev.source, ev.is_final);
                    commands
                        .entity(ev.source)
                        .insert(NumberInputValue::F32(ev.value));
                    let new_v = ev.value;
                    commands.queue(move |w: &mut World| {
                        if is_quat {
                            let mut tmp = Vec::new();
                            if !w.read_pod_resource_into(res_handle, &mut tmp) {
                                return;
                            }
                            let mut deg = read_quat_deg(&tmp, field_off as usize);
                            if let Some(slot) = deg.get_mut(lane_idx) {
                                *slot = new_v;
                            }
                            let q = Quat::from_euler(
                                EulerRot::XYZ,
                                deg[0].to_radians(),
                                deg[1].to_radians(),
                                deg[2].to_radians(),
                            );
                            let mut bytes = [0u8; 16];
                            for (i, c) in q.to_array().into_iter().enumerate() {
                                bytes[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
                            }
                            patch_pod_resource_bytes(w, res_handle, field_off, &bytes);
                        } else {
                            let lane_off = field_off.saturating_add((lane_idx as u32) * 4);
                            patch_pod_resource_bytes(w, res_handle, lane_off, &new_v.to_le_bytes());
                        }
                    });
                },
            );
    }
}

// ============================================================================
// DynamicStates Switcher
// ============================================================================

fn order_states_hierarchy(states: &[DynamicStateInfo]) -> Vec<(&DynamicStateInfo, usize)> {
    let mut out = Vec::with_capacity(states.len());
    let mut visited = vec![false; states.len()];

    fn visit<'a>(
        idx: usize,
        depth: usize,
        states: &'a [DynamicStateInfo],
        visited: &mut [bool],
        out: &mut Vec<(&'a DynamicStateInfo, usize)>,
    ) {
        if visited.get(idx).copied().unwrap_or(true) {
            return;
        }
        visited[idx] = true;
        let st = &states[idx];
        out.push((st, depth));
        for (child_idx, child) in states.iter().enumerate() {
            if let Some((parent_h, _)) = child.parent
                && parent_h == st.handle
            {
                visit(child_idx, depth + 1, states, visited, out);
            }
        }
    }

    for (i, st) in states.iter().enumerate() {
        if st.parent.is_none() {
            visit(i, 0, states, &mut visited, &mut out);
        }
    }
    for (i, _) in states.iter().enumerate() {
        if !visited[i] {
            visit(i, 1, states, &mut visited, &mut out);
        }
    }
    out
}

fn spawn_dynamic_state_group(
    world: &mut World,
    parent: Entity,
    state: &DynamicStateInfo,
    depth: usize,
    by_handle: &HashMap<HandleId, &DynamicStateInfo>,
) {
    let indent = (depth.min(4) * 12) as f32;
    let group = world
        .spawn((
            ChildOf(parent),
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                padding: UiRect {
                    left: px(indent),
                    ..Default::default()
                },
                width: percent(100),
                ..Default::default()
            },
        ))
        .id();

    let subtitle = state.parent.map(|(p_handle, req_var)| {
        let (p_name, v_name) = by_handle.get(&p_handle).map_or_else(
            || {
                (
                    format!("State({})", p_handle.0),
                    format!("Variant({req_var})"),
                )
            },
            |p| {
                let vn = p
                    .variant_names
                    .get(req_var as usize)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("Variant({req_var})"));
                (p.name.clone(), vn)
            },
        );
        format!("Requires {p_name}::{v_name}")
    });

    let header_row = spawn_row(world, group, JustifyContent::SpaceBetween);
    world.spawn((
        ChildOf(header_row),
        Text::new(state.name.clone()),
        ved_font(11.0),
        TextColor(theme::TEXT_PRIMARY),
    ));
    if let Some(sub) = subtitle {
        world.spawn((
            ChildOf(header_row),
            Text::new(sub),
            ved_font(9.5),
            TextColor(theme::TEXT_MUTED),
        ));
    }

    let btn_wrap = world
        .spawn((
            ChildOf(group),
            Node {
                flex_direction: FlexDirection::Row,
                flex_wrap: FlexWrap::Wrap,
                column_gap: px(4),
                row_gap: px(4),
                width: percent(100),
                ..Default::default()
            },
        ))
        .id();

    let is_substate = state.parent.is_some();
    let is_active_state = state.current_variant.is_some() || !is_substate;
    let handle = state.handle;

    for idx in 0..state.variant_count {
        let label = state
            .variant_names
            .get(idx as usize)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("Variant({idx})"));
        let is_current = state.current_variant == Some(idx);
        let (bg, fg) = state_button_colors(is_current, is_active_state);

        world
            .spawn((
                ChildOf(btn_wrap),
                UiWidgetButton,
                StateVariantButton {
                    state_handle: handle,
                    variant_index: idx,
                    is_substate,
                },
                Node {
                    padding: UiRect::axes(px(8), px(3)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(bg),
                Hovered::default(),
                children![(
                    StateVariantButtonText,
                    Text::new(label),
                    ved_font(10.5),
                    TextColor(fg),
                )],
            ))
            .observe(
                move |_ev: On<Activate>, dyn_states: Option<ResMut<DynamicStates>>| {
                    if let Some(mut ds) = dyn_states {
                        ds.set_next_state(handle, idx, false);
                    }
                },
            );
    }
}

fn state_button_colors(is_current: bool, is_active_state: bool) -> (Color, Color) {
    if is_current {
        (theme::ACCENT_GREEN, theme::TEXT_PRIMARY)
    } else if !is_active_state {
        (Color::srgba(0.14, 0.14, 0.14, 0.65), theme::TEXT_MUTED)
    } else {
        (theme::BG_FIELD, theme::TEXT_PRIMARY)
    }
}

// ============================================================================
// Live Sync (InlineStr Edits + 10 Hz Refresh)
// ============================================================================

/// Writes user edits from `InlineStr` text inputs back into the live POD resource.
fn ved_sync_pod_text_inputs(
    input_focus: Option<Res<InputFocus>>,
    mut text_q: Query<(Entity, &EditableText, &mut PodInlineStrWidget), Changed<EditableText>>,
    mut commands: Commands,
) {
    let focused = input_focus.as_ref().and_then(|f| f.get());
    for (ent, editable, mut widget) in &mut text_q {
        if focused != Some(ent) {
            continue;
        }
        let raw = editable.value().to_string();
        if raw == widget.last_synced {
            continue;
        }
        let truncated_owned = truncate_utf8(&raw, widget.capacity);
        let was_truncated = truncated_owned.len() < raw.len();
        widget.last_synced.clone_from(&truncated_owned);

        let res_handle = widget.res_handle;
        let offset = widget.offset;
        let cap = widget.capacity;
        commands.queue(move |w: &mut World| {
            let bytes = encode_inline_str(&truncated_owned, cap);
            patch_pod_resource_bytes(w, res_handle, offset, &bytes);
            if was_truncated && let Some(mut state) = w.get_resource_mut::<VedState>() {
                show_toast(&mut state, format!("Truncated string to {cap} bytes"));
            }
        });
    }
}

/// Refreshes `Systems` and `World` tab widgets at `10 Hz` without rebuilding the retained UI tree.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_refresh_systems_world_10hz(
    time: Res<Time>,
    mut timer: Local<Option<Timer>>,
    state: Res<VedState>,
    mut commands: Commands,
) {
    if !state.open || state.active_tab == VedTab::Entity {
        return;
    }
    let t = timer.get_or_insert_with(|| Timer::from_seconds(0.1, TimerMode::Repeating));
    t.tick(time.delta());
    if !t.just_finished() {
        return;
    }

    match state.active_tab {
        VedTab::Systems => {
            commands.queue(refresh_systems_tab_10hz);
        }
        VedTab::World => {
            commands.queue(refresh_world_tab_10hz);
        }
        VedTab::Entity => {}
    }
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn refresh_systems_tab_10hz(world: &mut World) {
    use std::fmt::Write as _;
    let mut buf = String::with_capacity(32);
    let mut timing_q = world.query::<(&mut SystemTimingText, &mut Text)>();
    for (mut timing, mut text) in timing_q.iter_mut(world) {
        if timing.schedule_name == "Startup" {
            if text.0 != "Ran on Load" {
                text.0.clear();
                text.0.push_str("Ran on Load");
            }
            continue;
        }
        let last = timing.last_duration_us.load(Ordering::Relaxed) as f64;
        let peak = timing.peak_duration_us.load(Ordering::Relaxed);
        if !timing.initialized {
            timing.ema_us = last;
            timing.initialized = true;
        } else {
            timing.ema_us = timing.ema_us * 0.8 + last * 0.2;
        }
        buf.clear();
        let _ = write!(&mut buf, "{:.1} µs (pk {peak})", timing.ema_us);
        if text.0 != buf {
            text.0.clone_from(&buf);
        }
    }
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn refresh_world_tab_10hz(world: &mut World) {
    // 1. Host telemetry (`FrameTime` & `InputSnapshot`)
    if let Some(ft) = world.get_resource::<FrameTime>().copied() {
        let formatted = format_frame_time(&ft);
        let mut q = world.query_filtered::<&mut Text, With<FrameTimeTelemetryText>>();
        for mut t in q.iter_mut(world) {
            if t.0 != formatted {
                t.0.clone_from(&formatted);
            }
        }
    }
    if let Some(snap) = world.get_resource::<InputSnapshot>().copied() {
        let formatted = format_input_snapshot(&snap);
        let mut q = world.query_filtered::<&mut Text, With<InputSnapshotTelemetryText>>();
        for mut t in q.iter_mut(world) {
            if t.0 != formatted {
                t.0.clone_from(&formatted);
            }
        }
    }

    // 2. Stats footer
    if let Some(tel) = world.get_resource::<VedTelemetry>() {
        let footer = format_world_stats(tel);
        let mut q = world.query_filtered::<&mut Text, With<WorldStatsFooterText>>();
        for mut t in q.iter_mut(world) {
            if t.0 != footer {
                t.0.clone_from(&footer);
            }
        }
    }

    // 3. `DynamicStates` highlighting
    let states = world.list_dynamic_states();
    let state_map: HashMap<HandleId, Option<u32>> = states
        .iter()
        .map(|s| (s.handle, s.current_variant))
        .collect();
    let mut state_btns = Vec::new();
    {
        let mut q = world.query::<(Entity, &StateVariantButton, &Children)>();
        for (btn_ent, meta, children) in q.iter(world) {
            let cur = state_map.get(&meta.state_handle).copied().flatten();
            let is_current = cur == Some(meta.variant_index);
            let is_active = cur.is_some() || !meta.is_substate;
            let (bg, fg) = state_button_colors(is_current, is_active);
            let child_vec: Vec<Entity> = children.iter().collect();
            state_btns.push((btn_ent, bg, fg, child_vec));
        }
    }
    for (btn_ent, bg, fg, child_vec) in state_btns {
        if world
            .get::<BackgroundColor>(btn_ent)
            .is_some_and(|c| c.0 != bg)
            && let Some(mut bg_comp) = world.get_mut::<BackgroundColor>(btn_ent)
        {
            bg_comp.0 = bg;
        }
        for child in child_vec {
            if world.get::<StateVariantButtonText>(child).is_some()
                && world.get::<TextColor>(child).is_some_and(|c| c.0 != fg)
                && let Some(mut tc) = world.get_mut::<TextColor>(child)
            {
                tc.0 = fg;
            }
        }
    }

    // 4. Inbound POD resource -> retained widget readback (skip active drag or focused input)
    let active_drag = world
        .get_resource::<VedState>()
        .and_then(|s| s.active_drag_widget);
    let focused_ent = world.get_resource::<InputFocus>().and_then(|f| f.get());

    let mut res_cache: HashMap<HandleId, Vec<u8>> = HashMap::new();
    let mut needed_handles: Vec<HandleId> = Vec::new();
    {
        let mut q = world.query::<&PodScalarNumberWidget>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodVecLaneWidget>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodBoolCheckboxWidget>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodEnumSelectWidget>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodInlineStrWidget>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodOptionEntityLabel>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    {
        let mut q = world.query::<&PodEntityLabel>();
        for w in q.iter(world) {
            needed_handles.push(w.res_handle);
        }
    }
    needed_handles.sort_by_key(|h| h.0);
    needed_handles.dedup();

    for handle in needed_handles {
        let mut buf = Vec::new();
        if world.read_pod_resource_into(handle, &mut buf) {
            res_cache.insert(handle, buf);
        }
    }

    // Scalar numbers
    let mut scalar_updates: Vec<(Entity, NumberInputValue)> = Vec::new();
    {
        let mut q = world.query::<(Entity, &PodScalarNumberWidget, &NumberInputValue, &Children)>();
        for (ent, widget, cur_val, children) in q.iter(world) {
            if active_drag == Some(ent) || is_focus_inside(focused_ent, ent, children, world) {
                continue;
            }
            let Some(buf) = res_cache.get(&widget.res_handle) else {
                continue;
            };
            if let Some(next_val) =
                decode_scalar_number(buf, widget.offset as usize, widget.type_tag)
                && *cur_val != next_val
            {
                scalar_updates.push((ent, next_val));
            }
        }
    }
    for (ent, next_val) in scalar_updates {
        world.entity_mut(ent).insert(next_val);
    }

    // Vec / Quat lanes
    let mut vec_updates: Vec<(Entity, NumberInputValue)> = Vec::new();
    {
        let mut q = world.query::<(Entity, &PodVecLaneWidget, &NumberInputValue, &Children)>();
        for (ent, widget, cur_val, children) in q.iter(world) {
            if active_drag == Some(ent) || is_focus_inside(focused_ent, ent, children, world) {
                continue;
            }
            let Some(buf) = res_cache.get(&widget.res_handle) else {
                continue;
            };
            let next_f32 = if widget.is_quat {
                let deg = read_quat_deg(buf, widget.offset as usize);
                deg.get(widget.lane as usize).copied().unwrap_or(0.0)
            } else {
                read_f32_le(buf, (widget.offset as usize) + (widget.lane as usize) * 4)
                    .unwrap_or(0.0)
            };
            let next_val = NumberInputValue::F32(next_f32);
            if *cur_val != next_val {
                vec_updates.push((ent, next_val));
            }
        }
    }
    for (ent, next_val) in vec_updates {
        world.entity_mut(ent).insert(next_val);
    }

    // Booleans
    let mut bool_updates: Vec<(Entity, bool)> = Vec::new();
    {
        let mut q = world.query::<(Entity, &PodBoolCheckboxWidget, Has<Checked>)>();
        for (ent, widget, is_checked) in q.iter(world) {
            let Some(buf) = res_cache.get(&widget.res_handle) else {
                continue;
            };
            let next = buf.get(widget.offset as usize).copied().unwrap_or(0) != 0;
            if is_checked != next {
                bool_updates.push((ent, next));
            }
        }
    }
    for (ent, next) in bool_updates {
        if next {
            world.entity_mut(ent).insert(Checked);
        } else {
            world.entity_mut(ent).remove::<Checked>();
        }
    }

    // Enums
    let mut enum_updates: Vec<(Entity, u8)> = Vec::new();
    {
        let mut q = world.query::<(Entity, &PodEnumSelectWidget)>();
        for (ent, widget) in q.iter(world) {
            let Some(buf) = res_cache.get(&widget.res_handle) else {
                continue;
            };
            let next = buf.get(widget.offset as usize).copied().unwrap_or(0);
            if next != widget.last_variant {
                enum_updates.push((ent, next));
            }
        }
    }
    for (sel_ent, next_disc) in enum_updates {
        if let Some(mut sel_comp) = world.get_mut::<PodEnumSelectWidget>(sel_ent) {
            sel_comp.last_variant = next_disc;
        }
        let target_row = find_select_row_by_index(world, sel_ent, usize::from(next_disc));
        if let Some(row_ent) = target_row {
            world.trigger(SetSelected {
                entity: sel_ent,
                row: row_ent,
            });
        }
    }

    // InlineStr
    let mut str_updates: Vec<(Entity, String)> = Vec::new();
    {
        let mut q = world.query::<(Entity, &PodInlineStrWidget, &EditableText)>();
        for (ent, widget, editable) in q.iter(world) {
            if focused_ent == Some(ent) {
                continue;
            }
            let Some(buf) = res_cache.get(&widget.res_handle) else {
                continue;
            };
            let next = read_inline_str_at(buf, widget.offset as usize, widget.capacity);
            if editable.value() != next.as_str() {
                str_updates.push((ent, next));
            }
        }
    }
    for (ent, next) in str_updates {
        if let Some(mut w) = world.get_mut::<PodInlineStrWidget>(ent) {
            w.last_synced.clone_from(&next);
        }
        if let Some(mut ed) = world.get_mut::<EditableText>(ent) {
            ed.queue_edit(TextEdit::SelectAll);
            ed.queue_edit(TextEdit::Insert(next.into()));
        }
    }

    // Entity / Option<Entity> labels
    let mut label_updates: Vec<(Entity, String)> = Vec::new();
    {
        let mut q = world.query::<(&PodOptionEntityLabel, &Children)>();
        for (widget, children) in q.iter(world) {
            if let Some(buf) = res_cache.get(&widget.res_handle)
                && let Some(bits) = read_u64_le(buf, widget.offset as usize)
                && let Some(text_ent) = children.iter().next()
            {
                label_updates.push((text_ent, format_option_entity_bits(bits)));
            }
        }
    }
    {
        let mut q = world.query::<(&PodEntityLabel, &Children)>();
        for (widget, children) in q.iter(world) {
            if let Some(buf) = res_cache.get(&widget.res_handle)
                && let Some(bits) = read_u64_le(buf, widget.offset as usize)
                && let Some(text_ent) = children.iter().next()
            {
                label_updates.push((text_ent, format_entity_bits(bits)));
            }
        }
    }
    for (text_ent, label) in label_updates {
        if let Some(mut text) = world.get_mut::<Text>(text_ent)
            && text.0 != label
        {
            text.0 = label;
        }
    }
}

fn find_select_row_by_index(world: &World, root: Entity, target_idx: usize) -> Option<Entity> {
    let mut stack = vec![root];
    while let Some(curr) = stack.pop() {
        if let Some(opt) = world.get::<OptionIndex>(curr)
            && opt.0 == target_idx
        {
            return Some(curr);
        }
        if let Some(children) = world.get::<Children>(curr) {
            stack.extend(children.iter());
        }
    }
    None
}

fn is_focus_inside(
    focused_ent: Option<Entity>,
    root: Entity,
    children: &Children,
    world: &World,
) -> bool {
    let Some(focused) = focused_ent else {
        return false;
    };
    if focused == root {
        return true;
    }
    let mut stack: Vec<Entity> = children.iter().collect();
    while let Some(curr) = stack.pop() {
        if curr == focused {
            return true;
        }
        if let Some(grand) = world.get::<Children>(curr) {
            stack.extend(grand.iter());
        }
    }
    false
}

// ============================================================================
// UI Builders & POD Helpers
// ============================================================================

fn spawn_card(world: &mut World, parent: Entity) -> Entity {
    world
        .spawn((
            ChildOf(parent),
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(5),
                padding: UiRect::all(px(8)),
                border_radius: BorderRadius::all(px(6)),
                border: UiRect::all(px(1)),
                width: percent(100),
                ..Default::default()
            },
            BackgroundColor(theme::BG_SURFACE),
            BorderColor::all(theme::BORDER),
        ))
        .id()
}

fn spawn_row(world: &mut World, parent: Entity, justify: JustifyContent) -> Entity {
    world
        .spawn((
            ChildOf(parent),
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: justify,
                align_items: AlignItems::Center,
                column_gap: px(6),
                width: percent(100),
                ..Default::default()
            },
        ))
        .id()
}

fn spawn_field_row(world: &mut World, parent: Entity, name: &str) -> Entity {
    let row = world
        .spawn((
            ChildOf(parent),
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                column_gap: px(6),
                width: percent(100),
                ..Default::default()
            },
        ))
        .id();
    world.spawn((
        ChildOf(row),
        Node {
            width: px(106),
            flex_shrink: 0.0,
            overflow: Overflow::clip(),
            ..Default::default()
        },
        Text::new(name.to_owned()),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));
    row
}

fn spawn_readonly_field_row(world: &mut World, parent: Entity, name: &str, summary: &str) {
    let row = spawn_field_row(world, parent, name);
    world.spawn((
        ChildOf(row),
        Text::new(summary.to_owned()),
        ved_font(10.5),
        TextColor(theme::TEXT_MUTED),
    ));
}

fn spawn_action_button<'w>(
    world: &'w mut World,
    parent: Entity,
    label: &str,
    bg: Color,
) -> EntityWorldMut<'w> {
    world.spawn((
        ChildOf(parent),
        UiWidgetButton,
        Node {
            padding: UiRect::axes(px(7), px(3)),
            border_radius: BorderRadius::all(px(4)),
            ..Default::default()
        },
        BackgroundColor(bg),
        Hovered::default(),
        children![(
            Text::new(label.to_owned()),
            ved_font(10.5),
            TextColor(theme::TEXT_PRIMARY),
        )],
    ))
}

fn update_drag_focus(state: &mut VedState, source: Entity, is_final: bool) {
    if is_final {
        if state.active_drag_widget == Some(source) {
            state.active_drag_widget = None;
        }
    } else {
        state.active_drag_widget = Some(source);
    }
}

fn patch_pod_resource_bytes(world: &mut World, res_handle: HandleId, offset: u32, patch: &[u8]) {
    let mut buf = Vec::new();
    if !world.read_pod_resource_into(res_handle, &mut buf) {
        return;
    }
    let start = offset as usize;
    let Some(end) = start.checked_add(patch.len()) else {
        return;
    };
    if let Some(dst) = buf.get_mut(start..end) {
        dst.copy_from_slice(patch);
        let _ = world.write_pod_resource(res_handle, &buf);
    }
}

fn write_int_to_resource(
    world: &mut World,
    res_handle: HandleId,
    offset: u32,
    type_tag: u32,
    val: i64,
) {
    match type_tag {
        FIELD_TYPE_U8 => {
            let b = val.clamp(0, i64::from(u8::MAX)) as u8;
            patch_pod_resource_bytes(world, res_handle, offset, &[b]);
        }
        FIELD_TYPE_I8 => {
            let b = val.clamp(i64::from(i8::MIN), i64::from(i8::MAX)) as i8;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_U16 => {
            let b = val.clamp(0, i64::from(u16::MAX)) as u16;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_I16 => {
            let b = val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_U32 => {
            let b = val.clamp(0, i64::from(u32::MAX)) as u32;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_I32 => {
            let b = val.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_U64 => {
            let b = val.max(0) as u64;
            patch_pod_resource_bytes(world, res_handle, offset, &b.to_le_bytes());
        }
        FIELD_TYPE_I64 => {
            patch_pod_resource_bytes(world, res_handle, offset, &val.to_le_bytes());
        }
        FIELD_TYPE_ENUM => {
            let b = val.clamp(0, i64::from(u8::MAX)) as u8;
            patch_pod_resource_bytes(world, res_handle, offset, &[b]);
        }
        _ => {}
    }
}

fn decode_scalar_number(buf: &[u8], off: usize, type_tag: u32) -> Option<NumberInputValue> {
    Some(match type_tag {
        FIELD_TYPE_U8 => NumberInputValue::I32(i32::from(*buf.get(off)?)),
        FIELD_TYPE_I8 => NumberInputValue::I32(i32::from(*buf.get(off)? as i8)),
        FIELD_TYPE_U16 => NumberInputValue::I32(i32::from(read_u16_le(buf, off)?)),
        FIELD_TYPE_I16 => NumberInputValue::I32(i32::from(read_i16_le(buf, off)?)),
        FIELD_TYPE_U32 => NumberInputValue::I64(i64::from(read_u32_le(buf, off)?)),
        FIELD_TYPE_I32 => NumberInputValue::I32(read_i32_le(buf, off)?),
        FIELD_TYPE_U64 => {
            NumberInputValue::I64(i64::try_from(read_u64_le(buf, off)?).unwrap_or(i64::MAX))
        }
        FIELD_TYPE_I64 => NumberInputValue::I64(read_i64_le(buf, off)?),
        FIELD_TYPE_F32 => NumberInputValue::F32(read_f32_le(buf, off)?),
        FIELD_TYPE_F64 => NumberInputValue::F64(read_f64_le(buf, off)?),
        FIELD_TYPE_ENUM => NumberInputValue::I32(i32::from(*buf.get(off)?)),
        _ => return None,
    })
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let s: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(s))
}

fn read_i16_le(buf: &[u8], off: usize) -> Option<i16> {
    let s: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
    Some(i16::from_le_bytes(s))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(s))
}

fn read_i32_le(buf: &[u8], off: usize) -> Option<i32> {
    let s: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(i32::from_le_bytes(s))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let s: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(s))
}

fn read_i64_le(buf: &[u8], off: usize) -> Option<i64> {
    let s: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(s))
}

fn read_f32_le(buf: &[u8], off: usize) -> Option<f32> {
    let s: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(f32::from_le_bytes(s))
}

fn read_f64_le(buf: &[u8], off: usize) -> Option<f64> {
    let s: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(f64::from_le_bytes(s))
}

fn read_quat_deg(buf: &[u8], off: usize) -> [f32; 3] {
    let x = read_f32_le(buf, off).unwrap_or(0.0);
    let y = read_f32_le(buf, off + 4).unwrap_or(0.0);
    let z = read_f32_le(buf, off + 8).unwrap_or(0.0);
    let w = read_f32_le(buf, off + 12).unwrap_or(1.0);
    let q = Quat::from_xyzw(x, y, z, w);
    let norm = if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    let (rx, ry, rz) = norm.to_euler(EulerRot::XYZ);
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

fn read_inline_str_at(buf: &[u8], off: usize, capacity: usize) -> String {
    let len = read_u32_le(buf, off).unwrap_or(0) as usize;
    let clamped = len.min(capacity);
    let Some(bytes) = buf.get(off + 4..off + 4 + clamped) else {
        return String::new();
    };
    match core::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(err) => core::str::from_utf8(&bytes[..err.valid_up_to()])
            .unwrap_or("")
            .to_owned(),
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn encode_inline_str(s: &str, capacity: usize) -> Vec<u8> {
    let mut out = vec![0u8; 4 + capacity];
    let mut end = s.len().min(capacity);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    out[..4].copy_from_slice(&(end as u32).to_le_bytes());
    out[4..4 + end].copy_from_slice(&s.as_bytes()[..end]);
    let _ = core::mem::size_of::<InlineStr<4>>();
    out
}

fn file_stem_label(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_owned()
}

fn format_frame_time(ft: &FrameTime) -> String {
    format!(
        "FrameTime · dt {:.4}s · fixed {:.4}s · t {:.2}s · #{}",
        ft.dt, ft.fixed_dt, ft.elapsed, ft.frame
    )
}

fn format_input_snapshot(snap: &InputSnapshot) -> String {
    let active_keys: u32 = snap.keys_down.iter().map(|w| w.count_ones()).sum();
    format!(
        "Input · cursor ({:.0}, {:.0}) · keys {active_keys}",
        snap.cursor_pos[0], snap.cursor_pos[1]
    )
}

fn format_world_stats(tel: &VedTelemetry) -> String {
    format!(
        "Entities: {} · Archetypes: {} · MatCache: {}",
        tel.entity_count, tel.archetype_count, tel.mat_cache_count
    )
}

fn format_entity_bits(bits: u64) -> String {
    if bits == 0 {
        return "None (0)".to_owned();
    }
    match Entity::try_from_bits(bits) {
        Some(e) => format!("{e}"),
        None => format!("Invalid({bits})"),
    }
}

fn format_option_entity_bits(bits: u64) -> String {
    if bits == 0 {
        "None".to_owned()
    } else {
        format_entity_bits(bits)
    }
}

fn format_f32_kratu(v: f32) -> String {
    if !v.is_finite() {
        return "0.0".to_owned();
    }
    let s = format!("{v:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.contains('.') {
        trimmed.to_owned()
    } else {
        format!("{trimmed}.0")
    }
}

fn format_f64_kratu(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".to_owned();
    }
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.contains('.') {
        trimmed.to_owned()
    } else {
        format!("{trimmed}.0")
    }
}

fn format_resource_as_kratu(meta: &KalpaTypeMeta, buf: &[u8]) -> String {
    let mut out = format!("resource {} {{\n", meta.name);
    for f in &meta.fields {
        let off = f.offset as usize;
        let size = f.size as usize;
        if off.saturating_add(size) > buf.len() {
            continue;
        }
        let line = match f.type_tag {
            FIELD_TYPE_BOOL => {
                let b = buf.get(off).copied().unwrap_or(0) != 0;
                format!("    {}: bool = {b},\n", f.name)
            }
            FIELD_TYPE_U8 => format!(
                "    {}: u8 = {},\n",
                f.name,
                buf.get(off).copied().unwrap_or(0)
            ),
            FIELD_TYPE_I8 => {
                format!(
                    "    {}: i8 = {},\n",
                    f.name,
                    buf.get(off).copied().unwrap_or(0) as i8
                )
            }
            FIELD_TYPE_U16 => format!(
                "    {}: u16 = {},\n",
                f.name,
                read_u16_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_I16 => format!(
                "    {}: i16 = {},\n",
                f.name,
                read_i16_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_U32 => format!(
                "    {}: u32 = {},\n",
                f.name,
                read_u32_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_I32 => format!(
                "    {}: i32 = {},\n",
                f.name,
                read_i32_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_U64 => format!(
                "    {}: u64 = {},\n",
                f.name,
                read_u64_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_I64 => format!(
                "    {}: i64 = {},\n",
                f.name,
                read_i64_le(buf, off).unwrap_or(0)
            ),
            FIELD_TYPE_F32 => format!(
                "    {}: f32 = {},\n",
                f.name,
                format_f32_kratu(read_f32_le(buf, off).unwrap_or(0.0))
            ),
            FIELD_TYPE_F64 => format!(
                "    {}: f64 = {},\n",
                f.name,
                format_f64_kratu(read_f64_le(buf, off).unwrap_or(0.0))
            ),
            FIELD_TYPE_VEC2 => format!(
                "    {}: vec2 = vec2({}, {}),\n",
                f.name,
                format_f32_kratu(read_f32_le(buf, off).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 4).unwrap_or(0.0)),
            ),
            FIELD_TYPE_VEC3 => format!(
                "    {}: vec3 = vec3({}, {}, {}),\n",
                f.name,
                format_f32_kratu(read_f32_le(buf, off).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 4).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 8).unwrap_or(0.0)),
            ),
            FIELD_TYPE_VEC4 => format!(
                "    {}: vec4 = vec4({}, {}, {}, {}),\n",
                f.name,
                format_f32_kratu(read_f32_le(buf, off).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 4).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 8).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 12).unwrap_or(0.0)),
            ),
            FIELD_TYPE_QUAT => format!(
                "    {}: quat = quat({}, {}, {}, {}),\n",
                f.name,
                format_f32_kratu(read_f32_le(buf, off).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 4).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 8).unwrap_or(0.0)),
                format_f32_kratu(read_f32_le(buf, off + 12).unwrap_or(1.0)),
            ),
            FIELD_TYPE_INLINE_STR => {
                let cap = size.saturating_sub(4);
                let s = read_inline_str_at(buf, off, cap)
                    .escape_default()
                    .to_string();
                format!("    {}: InlineStr<{cap}> = \"{s}\",\n", f.name)
            }
            FIELD_TYPE_ENUM => {
                let disc = buf.get(off).copied().unwrap_or(0);
                let vname = f
                    .enum_variants
                    .get(usize::from(disc))
                    .map(String::as_str)
                    .unwrap_or("Variant");
                format!("    // {}: {vname} ({disc})\n", f.name)
            }
            FIELD_TYPE_OPTION if size == 8 && f.type_hash == OPTION_ENTITY_TYPE_HASH => {
                let bits = read_u64_le(buf, off).unwrap_or(0);
                format!(
                    "    // {}: Option<Entity> = {}\n",
                    f.name,
                    format_option_entity_bits(bits)
                )
            }
            _ => format!("    // {}: POD ({size} B)\n", f.name),
        };
        out.push_str(&line);
    }
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VedPlugin;
    use bevy::time::TimeUpdateStrategy;
    use kalpa_runtime::{
        DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaWorldExt, ModId, ScheduleControl,
        SystemControlEntry,
    };
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    #[test]
    fn inline_str_and_kratu_resource_formatting_helpers() {
        assert_eq!(truncate_utf8("héllo", 2), "h");
        assert_eq!(truncate_utf8("abc", 10), "abc");

        let encoded = encode_inline_str("kalpa", 8);
        assert_eq!(encoded.len(), 12);
        assert_eq!(read_inline_str_at(&encoded, 0, 8), "kalpa");

        let meta = KalpaTypeMeta {
            handle: HandleId(1),
            name: "GameCfg".to_owned(),
            is_resource: true,
            is_tag: false,
            schema_hash: 0,
            size: 12,
            align: 4,
            fields: vec![
                KalpaFieldMeta {
                    name: "speed".to_owned(),
                    type_hash: 0,
                    type_tag: FIELD_TYPE_F32,
                    offset: 0,
                    size: 4,
                    enum_variants: Vec::new(),
                },
                KalpaFieldMeta {
                    name: "lives".to_owned(),
                    type_hash: 0,
                    type_tag: FIELD_TYPE_I32,
                    offset: 4,
                    size: 4,
                    enum_variants: Vec::new(),
                },
                KalpaFieldMeta {
                    name: "god_mode".to_owned(),
                    type_hash: 0,
                    type_tag: FIELD_TYPE_BOOL,
                    offset: 8,
                    size: 1,
                    enum_variants: Vec::new(),
                },
            ],
            default_bytes: vec![0; 12],
        };
        let mut buf = vec![0u8; 12];
        buf[0..4].copy_from_slice(&2.5_f32.to_le_bytes());
        buf[4..8].copy_from_slice(&3_i32.to_le_bytes());
        buf[8] = 1;
        let formatted = format_resource_as_kratu(&meta, &buf);
        assert!(formatted.contains("resource GameCfg"));
        assert!(formatted.contains("speed: f32 = 2.5"));
        assert!(formatted.contains("lives: i32 = 3"));
        assert!(formatted.contains("god_mode: bool = true"));
    }

    #[test]
    fn systems_tab_mounting_and_10hz_refresh_headless() {
        let mut app = crate::new_headless_ved_app(VedPlugin {
            start_open: true,
            ..Default::default()
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            110,
        )));

        let last_us = Arc::new(AtomicU64::new(120));
        let peak_us = Arc::new(AtomicU64::new(240));
        {
            let mut sc = app.world_mut().resource_mut::<ScheduleControl>();
            sc.entries.push(SystemControlEntry {
                mod_id: ModId(1),
                name: "boot_init".to_owned(),
                schedule_name: "Startup".to_owned(),
                enabled: Arc::new(AtomicBool::new(true)),
                last_duration_us: Arc::new(AtomicU64::new(15)),
                peak_duration_us: Arc::new(AtomicU64::new(15)),
            });
            sc.entries.push(SystemControlEntry {
                mod_id: ModId(1),
                name: "tick_orbit".to_owned(),
                schedule_name: "Update".to_owned(),
                enabled: Arc::new(AtomicBool::new(true)),
                last_duration_us: Arc::clone(&last_us),
                peak_duration_us: Arc::clone(&peak_us),
            });
        }
        app.world_mut().resource_mut::<VedState>().active_tab = VedTab::Systems;
        app.update();

        assert_eq!(
            app.world().resource::<VedActiveTabTracker>().mounted_tab,
            Some(VedTab::Systems)
        );
        let mut timing_q = app.world_mut().query::<(&SystemTimingText, &Text)>();
        let items: Vec<(String, String)> = timing_q
            .iter(app.world())
            .map(|(st, t)| (st.schedule_name.clone(), t.0.clone()))
            .collect();
        assert_eq!(items.len(), 2);
        assert!(
            items
                .iter()
                .any(|(s, t)| s == "Startup" && t == "Ran on Load")
        );
        assert!(
            items
                .iter()
                .any(|(s, t)| s == "Update" && t.contains("pk 240"))
        );

        // Update timing atomics and step 110ms so 10 Hz refresh updates SystemTimingText.
        last_us.store(500, Ordering::Relaxed);
        peak_us.store(500, Ordering::Relaxed);
        app.update();

        let mut timing_q2 = app.world_mut().query::<(&SystemTimingText, &Text)>();
        let updated_update = timing_q2
            .iter(app.world())
            .find(|(st, _)| st.schedule_name == "Update")
            .map(|(_, t)| t.0.clone())
            .expect("Update timing text");
        assert!(
            updated_update.contains("pk 500"),
            "expected peak 500 in {updated_update}"
        );
    }

    #[test]
    fn world_tab_mounting_pod_resources_dynamic_states_and_10hz_refresh_headless() {
        let mut app = crate::new_headless_ved_app(VedPlugin {
            start_open: true,
            ..Default::default()
        });
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            110,
        )));

        let kratu_src = r#"
module ved::world_test;
enum Phase { Menu, Play }
resource WorldCfg {
    gravity: f32 = 9.8,
    score: i32 = 10,
    paused_flag: bool = false,
    title: InlineStr<16> = "arena",
    phase: Phase = Phase::Menu,
}
"#;
        app.world_mut()
            .reload_kratu_source(kratu_src, "world_test.kratu", DEFAULT_MOD_HEAP_LIMIT)
            .expect("load world_test");

        let (parent_h, child_h) = {
            let mut ds = app.world_mut().resource_mut::<DynamicStates>();
            let p = HandleId(101);
            let c = HandleId(102);
            ds.register_state(p, None, 2, 0);
            ds.set_state_metadata(p, "GameMode", vec!["Menu".into(), "Play".into()]);
            ds.register_state(c, Some((p, 1)), 2, 0);
            ds.set_state_metadata(c, "PlaySub", vec!["Wave".into(), "Boss".into()]);
            (p, c)
        };

        app.world_mut().resource_mut::<VedState>().active_tab = VedTab::World;
        app.update();

        assert_eq!(
            app.world().resource::<VedActiveTabTracker>().mounted_tab,
            Some(VedTab::World)
        );
        assert_eq!(
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&Text, With<FrameTimeTelemetryText>>();
                q.iter(app.world()).count()
            },
            1
        );
        assert_eq!(
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&Text, With<InputSnapshotTelemetryText>>();
                q.iter(app.world()).count()
            },
            1
        );
        assert_eq!(
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&Text, With<WorldStatsFooterText>>();
                q.iter(app.world()).count()
            },
            1
        );
        assert_eq!(
            {
                let mut q = app.world_mut().query::<&StateVariantButton>();
                q.iter(app.world()).count()
            },
            4
        );
        assert!(
            {
                let mut q = app.world_mut().query::<&PodScalarNumberWidget>();
                q.iter(app.world()).count()
            } >= 2
        );
        assert_eq!(
            {
                let mut q = app.world_mut().query::<&PodBoolCheckboxWidget>();
                q.iter(app.world()).count()
            },
            1
        );
        assert_eq!(
            {
                let mut q = app.world_mut().query::<&PodEnumSelectWidget>();
                q.iter(app.world()).count()
            },
            1
        );
        assert_eq!(
            {
                let mut q = app.world_mut().query::<&PodInlineStrWidget>();
                q.iter(app.world()).count()
            },
            1
        );

        // Mutate WorldCfg POD resource and transition GameMode -> Play (1), then step 110ms.
        let cfg_meta = app
            .world()
            .kalpa_types()
            .iter()
            .find(|t| t.name == "WorldCfg")
            .expect("WorldCfg")
            .clone();
        let mut buf = Vec::new();
        assert!(
            app.world()
                .read_pod_resource_into(cfg_meta.handle, &mut buf)
        );
        if let Some(f_grav) = cfg_meta.fields.iter().find(|f| f.name == "gravity") {
            let off = f_grav.offset as usize;
            buf[off..off + 4].copy_from_slice(&12.5_f32.to_le_bytes());
        }
        if let Some(f_flag) = cfg_meta.fields.iter().find(|f| f.name == "paused_flag") {
            buf[f_flag.offset as usize] = 1;
        }
        app.world_mut()
            .write_pod_resource(cfg_meta.handle, &buf)
            .expect("write WorldCfg");

        app.world_mut()
            .resource_mut::<DynamicStates>()
            .set_next_state(parent_h, 1, false);
        app.update();
        app.update();

        assert_eq!(
            app.world()
                .resource::<DynamicStates>()
                .current_variant(parent_h),
            Some(1)
        );
        assert_eq!(
            app.world()
                .resource::<DynamicStates>()
                .current_variant(child_h),
            Some(0)
        );

        let grav_off = cfg_meta
            .fields
            .iter()
            .find(|f| f.name == "gravity")
            .expect("gravity")
            .offset;
        let mut scalar_q = app
            .world_mut()
            .query::<(&PodScalarNumberWidget, &NumberInputValue)>();
        let grav_val = scalar_q
            .iter(app.world())
            .find(|(w, _)| w.res_handle == cfg_meta.handle && w.offset == grav_off)
            .map(|(_, v)| *v);
        assert_eq!(grav_val, Some(NumberInputValue::F32(12.5)));

        let mut bool_q = app
            .world_mut()
            .query::<(&PodBoolCheckboxWidget, Has<Checked>)>();
        assert!(
            bool_q
                .iter(app.world())
                .any(|(w, checked)| w.res_handle == cfg_meta.handle && checked)
        );

        let mut btn_q = app
            .world_mut()
            .query::<(&StateVariantButton, &BackgroundColor)>();
        let play_bg = btn_q
            .iter(app.world())
            .find(|(b, _)| b.state_handle == parent_h && b.variant_index == 1)
            .map(|(_, bg)| bg.0);
        assert_eq!(play_bg, Some(theme::ACCENT_GREEN));

        let mut footer_q = app
            .world_mut()
            .query_filtered::<&Text, With<WorldStatsFooterText>>();
        let footer = &footer_q.single(app.world()).expect("footer").0;
        assert!(footer.contains("Entities:") && footer.contains("Archetypes:"));
    }
}
