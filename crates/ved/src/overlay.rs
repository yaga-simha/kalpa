#![forbid(unsafe_code)]
//! VEd overlay chrome: `F12` toggle, `InputSnapshot` arbitration, transport pill, `LKG Active` banner, and `10 Hz` telemetry.

use bevy::feathers::controls::FeathersTextInput;
use bevy::input_focus::InputFocus;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::scene::bsn;
use bevy::text::{EditableText, FontSize};
use bevy::ui_widgets::{Activate, Button as UiWidgetButton};
use kalpa_runtime::{
    InputSnapshot, KalpaDynamicSet, KalpaInputSet, KalpaWorldExt, KratuAssetRegistry,
    KratuAssetStatus, SimTransport, SurfaceMaterialCache, reload_kratu_assets,
};

use crate::{VedInputFocus, VedState, VedTab, VedTelemetry, open_in_external_editor, theme};

/// Helper building a compact `TextFont` at pixel size `px_size`.
pub(crate) fn ved_font(px_size: f32) -> TextFont {
    TextFont {
        font_size: FontSize::Px(px_size),
        ..Default::default()
    }
}

/// Marker for every top-level VEd UI node used for hover detection and focus arbitration.
#[derive(Component)]
pub(crate) struct VedUiNode;

/// Marker on the collapsed corner pill (`120 FPS · F12`).
#[derive(Component)]
struct VedCornerPill;
#[derive(Component)]
struct VedCornerText;

/// Marker on the top floating transport pill.
#[derive(Component)]
struct VedTopPill;
#[derive(Component)]
struct VedPlayBtnText;
#[derive(Component)]
struct VedDetachBtnText;
#[derive(Component)]
struct VedTopFpsText;

/// Marker on the single collapsible right-hand drawer.
#[derive(Component)]
struct VedDrawerRoot;
/// Marker on the scrollable body inside the right drawer where tabs mount their retained trees.
#[derive(Component)]
pub(crate) struct VedDrawerBody;
/// Marker on the 3 tab selector buttons (`Entity`, `Systems`, `World`).
#[derive(Component)]
struct VedTabBtn(VedTab);

/// Marker on the automatic `LKG Active` error banner (shown even when collapsed).
#[derive(Component)]
struct VedLkgBanner;
#[derive(Component)]
struct VedLkgText;
#[derive(Resource, Default)]
struct VedLatestLkgTarget {
    path: String,
    line: Option<u32>,
    col: Option<u32>,
}

/// Marker on the transient toast pill.
#[derive(Component)]
struct VedToastPill;
#[derive(Component)]
struct VedToastText;

/// Marker on the fallback clipboard modal shown when OS clipboard pipes are unavailable.
#[derive(Component)]
struct VedClipboardModal;

/// Tracks tab switches so the drawer body only rebuilds when the active tab changes.
#[derive(Resource, Default)]
pub(crate) struct VedActiveTabTracker {
    pub(crate) mounted_tab: Option<VedTab>,
}

pub(crate) fn register(app: &mut App) {
    app.init_resource::<VedLatestLkgTarget>()
        .init_resource::<VedActiveTabTracker>()
        .add_systems(Startup, setup_ved_overlay)
        .add_systems(
            PreUpdate,
            ved_arbitrate_input_focus
                .after(KalpaInputSet)
                .before(KalpaDynamicSet),
        )
        .add_systems(
            Update,
            (
                ved_hotkeys_and_visibility,
                ved_refresh_10hz,
                ved_update_toasts_and_clipboard,
            ),
        );
}

/// Sets a transient toast notification on [`VedState`].
pub(crate) fn show_toast(state: &mut VedState, msg: impl Into<String>) {
    state.last_toast = Some((msg.into(), 2.5));
}

/// Despawns all current children of [`VedDrawerBody`] before mounting a tab's retained tree.
pub(crate) fn clear_drawer_body(
    commands: &mut Commands,
    body: Entity,
    children: Option<&Children>,
) {
    if let Some(children) = children {
        for child in children.iter() {
            commands.entity(child).despawn();
        }
    }
    let _ = body;
}

/// Spawns the collapsed corner pill, top floating transport pill, right translucent drawer,
/// automatic `LKG Active` banner, and transient toast / clipboard fallback widgets.
fn setup_ved_overlay(mut commands: Commands, state: Res<VedState>) {
    let open_vis = if state.open {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let collapsed_vis = if state.open {
        Visibility::Hidden
    } else {
        Visibility::Visible
    };

    // 1. Collapsed Corner Pill (`120 FPS · F12` — clickable to expand VEd)
    commands
        .spawn((
            VedUiNode,
            VedCornerPill,
            UiWidgetButton,
            collapsed_vis,
            Node {
                position_type: PositionType::Absolute,
                top: px(10),
                right: px(12),
                padding: UiRect::axes(px(10), px(5)),
                border_radius: BorderRadius::all(px(6)),
                border: UiRect::all(px(1)),
                align_items: AlignItems::Center,
                ..Default::default()
            },
            BackgroundColor(theme::BG_PANEL),
            BorderColor::all(theme::BORDER),
            Hovered::default(),
            GlobalZIndex(900),
            children![(
                VedCornerText,
                Text::new("VEd · F12"),
                ved_font(11.5),
                TextColor(theme::TEXT_MUTED),
            )],
        ))
        .observe(|_ev: On<Activate>, mut state: ResMut<VedState>| {
            state.open = true;
        });

    // 2. Slim Top Floating Transport Pill
    commands
        .spawn((
            VedUiNode,
            VedTopPill,
            open_vis,
            Node {
                position_type: PositionType::Absolute,
                top: px(10),
                left: px(12),
                padding: UiRect::axes(px(8), px(4)),
                column_gap: px(6),
                border_radius: BorderRadius::all(px(6)),
                border: UiRect::all(px(1)),
                align_items: AlignItems::Center,
                flex_direction: FlexDirection::Row,
                ..Default::default()
            },
            BackgroundColor(theme::BG_PANEL),
            BorderColor::all(theme::BORDER),
            Hovered::default(),
            GlobalZIndex(900),
        ))
        .with_children(|row| {
            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    VedPlayBtnText,
                    Text::new("Pause (Space)"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(|_ev: On<Activate>, mut transport: ResMut<SimTransport>| {
                transport.paused = !transport.paused;
            });

            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new("Step (.)"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(|_ev: On<Activate>, mut transport: ResMut<SimTransport>| {
                transport.paused = true;
                transport.step_once = true;
            });

            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new("Once (O)"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(|_ev: On<Activate>, mut commands: Commands| {
                commands.queue(|w: &mut World| {
                    let _ = w.trigger_once_systems();
                });
            });

            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new("Reload (R)"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(|_ev: On<Activate>, mut commands: Commands| {
                commands.queue(|w: &mut World| reload_kratu_assets(w));
            });

            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    VedDetachBtnText,
                    Text::new("Game Cam (C)"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(|_ev: On<Activate>, mut state: ResMut<VedState>| {
                state.detach_cam = !state.detach_cam;
            });

            row.spawn((
                VedTopFpsText,
                Text::new("-- FPS"),
                ved_font(11.5),
                TextColor(theme::TEXT_MUTED),
            ));

            row.spawn((
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(6), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new("F12"),
                    ved_font(11.0),
                    TextColor(theme::TEXT_MUTED),
                )],
            ))
            .observe(|_ev: On<Activate>, mut state: ResMut<VedState>| {
                state.open = false;
            });
        });

    // 3. Single Collapsible Translucent Right Drawer (~300px)
    commands
        .spawn((
            VedUiNode,
            VedDrawerRoot,
            open_vis,
            Node {
                position_type: PositionType::Absolute,
                top: px(10),
                right: px(10),
                bottom: px(10),
                width: px(304),
                flex_direction: FlexDirection::Column,
                border_radius: BorderRadius::all(px(6)),
                border: UiRect::all(px(1)),
                padding: UiRect::all(px(8)),
                row_gap: px(6),
                ..Default::default()
            },
            BackgroundColor(theme::BG_PANEL),
            BorderColor::all(theme::BORDER),
            Hovered::default(),
            GlobalZIndex(900),
        ))
        .with_children(|drawer| {
            // Compact tab bar: [Entity] [Systems] [World]
            drawer
                .spawn((Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: px(4),
                    width: percent(100),
                    ..Default::default()
                },))
                .with_children(|tabs| {
                    for (tab, label) in [
                        (VedTab::Entity, "Entity"),
                        (VedTab::Systems, "Systems"),
                        (VedTab::World, "World"),
                    ] {
                        let active = state.active_tab == tab;
                        tabs.spawn((
                            UiWidgetButton,
                            VedTabBtn(tab),
                            Node {
                                flex_grow: 1.0,
                                justify_content: JustifyContent::Center,
                                padding: UiRect::axes(px(8), px(5)),
                                border_radius: BorderRadius::all(px(4)),
                                ..Default::default()
                            },
                            BackgroundColor(if active {
                                theme::ACCENT_BLUE
                            } else {
                                theme::BG_FIELD
                            }),
                            Hovered::default(),
                            children![(
                                Text::new(label),
                                ved_font(12.0),
                                TextColor(theme::TEXT_PRIMARY),
                            )],
                        ))
                        .observe(
                            move |_ev: On<Activate>, mut state: ResMut<VedState>| {
                                state.active_tab = tab;
                            },
                        );
                    }
                });

            // Scrollable Drawer Body (populated by active tab's retained UI)
            drawer.spawn((
                VedDrawerBody,
                Node {
                    flex_grow: 1.0,
                    flex_direction: FlexDirection::Column,
                    overflow: Overflow::scroll_y(),
                    row_gap: px(6),
                    width: percent(100),
                    ..Default::default()
                },
                ScrollPosition::default(),
            ));
        });

    // 4. Automatic LKG Active Error Banner (visible even when collapsed!)
    commands
        .spawn((
            VedUiNode,
            VedLkgBanner,
            Visibility::Hidden,
            Node {
                position_type: PositionType::Absolute,
                bottom: px(12),
                left: px(12),
                padding: UiRect::axes(px(10), px(6)),
                column_gap: px(8),
                border_radius: BorderRadius::all(px(6)),
                border: UiRect::all(px(1)),
                align_items: AlignItems::Center,
                flex_direction: FlexDirection::Row,
                ..Default::default()
            },
            BackgroundColor(Color::srgba(0.24, 0.08, 0.08, 0.94)),
            BorderColor::all(theme::ACCENT_RED),
            Hovered::default(),
            GlobalZIndex(950),
        ))
        .with_children(|banner| {
            banner.spawn((
                VedLkgText,
                Text::new("LKG Active"),
                ved_font(11.5),
                TextColor(theme::TEXT_PRIMARY),
            ));
            banner
                .spawn((
                    UiWidgetButton,
                    Node {
                        padding: UiRect::axes(px(8), px(4)),
                        border_radius: BorderRadius::all(px(4)),
                        ..Default::default()
                    },
                    BackgroundColor(theme::ACCENT_BLUE),
                    Hovered::default(),
                    children![(
                        Text::new("Open in Editor"),
                        ved_font(11.5),
                        TextColor(theme::TEXT_PRIMARY),
                    )],
                ))
                .observe(
                    |_ev: On<Activate>, target: Res<VedLatestLkgTarget>, state: Res<VedState>| {
                        if !target.path.is_empty() {
                            open_in_external_editor(
                                state.external_editor.as_deref(),
                                &target.path,
                                target.line,
                                target.col,
                            );
                        }
                    },
                );
        });

    // 5. Transient Toast Pill
    commands.spawn((
        VedUiNode,
        VedToastPill,
        Visibility::Hidden,
        Node {
            position_type: PositionType::Absolute,
            bottom: px(12),
            right: px(326),
            padding: UiRect::axes(px(10), px(5)),
            border_radius: BorderRadius::all(px(6)),
            border: UiRect::all(px(1)),
            ..Default::default()
        },
        BackgroundColor(theme::BG_SURFACE),
        BorderColor::all(theme::ACCENT_BLUE),
        GlobalZIndex(940),
        children![(
            VedToastText,
            Text::new(""),
            ved_font(11.5),
            TextColor(theme::TEXT_PRIMARY),
        )],
    ));
}

/// Arbitrates [`VedInputFocus`] in `PreUpdate` and masks [`InputSnapshot`] whenever VEd owns focus.
fn ved_arbitrate_input_focus(
    state: Res<VedState>,
    input_focus: Option<Res<InputFocus>>,
    text_inputs: Query<(), With<EditableText>>,
    ui_nodes: Query<(&Hovered, &Visibility), With<VedUiNode>>,
    mut ved_focus: ResMut<VedInputFocus>,
    mut snapshot: Option<ResMut<InputSnapshot>>,
) {
    let text_active = input_focus
        .as_ref()
        .and_then(|f| f.get())
        .is_some_and(|e| text_inputs.get(e).is_ok());
    let ui_hovered = state.active_drag_widget.is_some()
        || ui_nodes
            .iter()
            .any(|(h, vis)| h.0 && *vis != Visibility::Hidden);

    let next_focus = if text_active {
        VedInputFocus::VedTextInput
    } else if ui_hovered || (state.open && state.detach_cam) {
        VedInputFocus::VedHoverOrDrag
    } else {
        VedInputFocus::Game
    };
    *ved_focus = next_focus;

    if let Some(ref mut snap) = snapshot {
        match next_focus {
            VedInputFocus::Game => {}
            VedInputFocus::VedHoverOrDrag => {
                snap.mouse_buttons = 0;
                snap.scroll_delta = [0.0, 0.0];
                if state.open && state.detach_cam {
                    snap.keys_down = [0; 4];
                    snap.keys_just_pressed = [0; 4];
                }
            }
            VedInputFocus::VedTextInput => {
                *snap.as_mut() = InputSnapshot::default();
            }
        }
    }
}

type VedVisQuery<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static VedCornerPill>,
        Option<&'static VedTopPill>,
        Option<&'static VedDrawerRoot>,
        &'static mut Visibility,
    ),
>;

type VedTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static VedCornerText>,
        Option<&'static VedTopFpsText>,
        Option<&'static VedPlayBtnText>,
        Option<&'static VedDetachBtnText>,
        Option<&'static VedLkgText>,
        &'static mut Text,
    ),
>;

/// Handles the 6 global/overlay VEd hotkeys and syncs open/collapsed + tab highlight visuals.
fn ved_hotkeys_and_visibility(
    keys: Res<ButtonInput<KeyCode>>,
    ved_focus: Res<VedInputFocus>,
    mut state: ResMut<VedState>,
    mut transport: ResMut<SimTransport>,
    mut commands: Commands,
    mut vis_q: VedVisQuery,
    mut tab_btns: Query<(&VedTabBtn, &mut BackgroundColor)>,
) {
    if keys.just_pressed(KeyCode::F12) || keys.just_pressed(KeyCode::Backquote) {
        state.open = !state.open;
    }

    if state.open && *ved_focus != VedInputFocus::VedTextInput {
        if keys.just_pressed(KeyCode::Space) {
            transport.paused = !transport.paused;
        }
        if keys.just_pressed(KeyCode::Period) {
            transport.paused = true;
            transport.step_once = true;
        }
        if keys.just_pressed(KeyCode::KeyO) {
            commands.queue(|w: &mut World| {
                let _ = w.trigger_once_systems();
            });
        }
        if keys.just_pressed(KeyCode::KeyR) {
            commands.queue(|w: &mut World| reload_kratu_assets(w));
        }
        if keys.just_pressed(KeyCode::KeyC) {
            state.detach_cam = !state.detach_cam;
        }
    }

    let (open_vis, collapsed_vis) = if state.open {
        (Visibility::Visible, Visibility::Hidden)
    } else {
        (Visibility::Hidden, Visibility::Visible)
    };
    for (corner, top, drawer, mut vis) in &mut vis_q {
        if corner.is_some() {
            *vis = collapsed_vis;
        } else if top.is_some() || drawer.is_some() {
            *vis = open_vis;
        }
    }
    for (btn, mut bg) in &mut tab_btns {
        bg.0 = if btn.0 == state.active_tab {
            theme::ACCENT_BLUE
        } else {
            theme::BG_FIELD
        };
    }
}

/// Updates `10 Hz` telemetry, top-pill state labels, and the automatic `LKG Active` error banner.
#[allow(clippy::too_many_arguments)]
fn ved_refresh_10hz(
    time: Res<Time>,
    world_entities: &bevy::ecs::entity::Entities,
    world_archetypes: &bevy::ecs::archetype::Archetypes,
    mat_cache: Option<Res<SurfaceMaterialCache>>,
    asset_reg: Option<Res<KratuAssetRegistry>>,
    transport: Res<SimTransport>,
    state: Res<VedState>,
    mut telemetry: ResMut<VedTelemetry>,
    mut lkg_target: ResMut<VedLatestLkgTarget>,
    mut text_q: VedTextQuery,
    mut lkg_banner: Query<&mut Visibility, With<VedLkgBanner>>,
) {
    let dt = time.delta_secs();
    if dt > 0.0 {
        let inst_fps = 1.0 / dt;
        telemetry.fps = if telemetry.fps == 0.0 {
            inst_fps
        } else {
            telemetry.fps * 0.9 + inst_fps * 0.1
        };
        telemetry.frame_ms = if telemetry.frame_ms == 0.0 {
            dt * 1000.0
        } else {
            telemetry.frame_ms * 0.9 + (dt * 1000.0) * 0.1
        };
    }

    telemetry.timer.tick(time.delta());
    if !telemetry.timer.just_finished() {
        return;
    }

    telemetry.entity_count = world_entities.len() as usize;
    telemetry.archetype_count = world_archetypes.len();
    telemetry.mat_cache_count = mat_cache.map_or(0, |m| m.len());

    let fps_str = format!("{:.0} FPS · {:.1} ms", telemetry.fps, telemetry.frame_ms);
    let corner_str = format!("{:.0} FPS · F12", telemetry.fps);
    let play_str = if transport.paused {
        "Play (Space)".to_owned()
    } else {
        "Pause (Space)".to_owned()
    };
    let detach_str = if state.detach_cam {
        "Detach Cam (C)".to_owned()
    } else {
        "Game Cam (C)".to_owned()
    };

    let first_failure = asset_reg.as_ref().and_then(|reg| {
        reg.statuses().find_map(|(_, path, status)| match status {
            KratuAssetStatus::Failed {
                lkg_active,
                diagnostics,
            } => Some((path, *lkg_active, diagnostics.first())),
            KratuAssetStatus::Loaded { .. } => None,
        })
    });

    let lkg_msg = first_failure.map(|(path, lkg_active, diag)| {
        let loc = match diag.and_then(|d| d.line.map(|l| (l, d.col))) {
            Some((l, Some(c))) => format!("{path}:{l}:{c}"),
            Some((l, None)) => format!("{path}:{l}"),
            None => path.to_owned(),
        };
        let msg = diag.map_or("compile/load failed", |d| d.message.as_str());
        let tag = if lkg_active {
            "LKG Active"
        } else {
            "Load Failed"
        };
        lkg_target.path = path.to_owned();
        lkg_target.line = diag.and_then(|d| d.line);
        lkg_target.col = diag.and_then(|d| d.col);
        format!("{tag} · {loc} — {msg}")
    });

    for (corner, fps_t, play_t, detach_t, lkg_t, mut text) in &mut text_q {
        if corner.is_some() {
            text.0 = corner_str.clone();
        } else if fps_t.is_some() {
            text.0 = fps_str.clone();
        } else if play_t.is_some() {
            text.0 = play_str.clone();
        } else if detach_t.is_some() {
            text.0 = detach_str.clone();
        } else if lkg_t.is_some()
            && let Some(ref msg) = lkg_msg
        {
            text.0 = msg.clone();
        }
    }

    let lkg_vis = if lkg_msg.is_some() {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut v in &mut lkg_banner {
        *v = lkg_vis;
    }
}

/// Ticks transient toast notifications and opens/closes the clipboard fallback modal.
fn ved_update_toasts_and_clipboard(
    time: Res<Time>,
    mut commands: Commands,
    mut state: ResMut<VedState>,
    mut toast_vis: Query<&mut Visibility, With<VedToastPill>>,
    mut toast_text: Query<&mut Text, With<VedToastText>>,
    clipboard_modals: Query<Entity, With<VedClipboardModal>>,
) {
    if let Some((msg, rem)) = state.last_toast.as_mut() {
        *rem -= time.delta_secs();
        let text = msg.clone();
        let expired = *rem <= 0.0;
        if expired {
            state.last_toast = None;
            for mut v in &mut toast_vis {
                *v = Visibility::Hidden;
            }
        } else {
            for mut t in &mut toast_text {
                t.0 = text.clone();
            }
            for mut v in &mut toast_vis {
                *v = Visibility::Visible;
            }
        }
    } else {
        for mut v in &mut toast_vis {
            *v = Visibility::Hidden;
        }
    }

    if let Some(snippet) = state.clipboard_fallback.take() {
        for e in &clipboard_modals {
            commands.entity(e).despawn();
        }
        let modal_ent = commands
            .spawn((
                VedUiNode,
                VedClipboardModal,
                Node {
                    position_type: PositionType::Absolute,
                    bottom: px(52),
                    right: px(326),
                    width: px(360),
                    padding: UiRect::all(px(8)),
                    row_gap: px(6),
                    flex_direction: FlexDirection::Column,
                    border_radius: BorderRadius::all(px(6)),
                    border: UiRect::all(px(1)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_SURFACE),
                BorderColor::all(theme::ACCENT_BLUE),
                GlobalZIndex(960),
                children![(
                    Text::new("Copy snippet (Cmd/Ctrl+C):"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_MUTED),
                )],
            ))
            .id();
        commands
            .queue_spawn_scene(bsn! { @FeathersTextInput })
            .insert((ChildOf(modal_ent), EditableText::new(snippet)));
        commands
            .spawn((
                ChildOf(modal_ent),
                UiWidgetButton,
                Node {
                    padding: UiRect::axes(px(8), px(4)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                BackgroundColor(theme::BG_FIELD),
                Hovered::default(),
                children![(
                    Text::new("Close"),
                    ved_font(11.5),
                    TextColor(theme::TEXT_PRIMARY),
                )],
            ))
            .observe(
                |_ev: On<Activate>,
                 mut commands: Commands,
                 q: Query<Entity, With<VedClipboardModal>>| {
                    for e in &q {
                        commands.entity(e).despawn();
                    }
                },
            );
    }
}
