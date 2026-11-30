#![forbid(unsafe_code)]
//! VEd overlay chrome: `F12` toggle, `InputSnapshot` arbitration, transport pill, `LKG Active` banner, and `10 Hz` telemetry.

use std::fmt::Write as _;

use bevy::feathers::controls::FeathersTextInput;
use bevy::input_focus::InputFocus;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::scene::bsn;
use bevy::text::{EditableText, FontSize, TextEdit};
use bevy::ui_widgets::{Activate, Button as UiWidgetButton};
use kalpa_runtime::{
    InputSnapshot, KalpaDynamicSet, KalpaInputSet, KalpaWorldExt, KratuAssetRegistry,
    KratuAssetStatus, SimTransport, SurfaceMaterialCache, reload_kratu_assets,
};

use crate::{VedInputFocus, VedState, VedTab, VedTelemetry, open_in_external_editor_in, theme};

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
/// Marker on the persistent `Entity` tab filter bar isolated outside [`VedDrawerBody`].
#[derive(Component)]
pub(crate) struct VedEntityFilterBar;
/// Marker on the persistent `EditableText` filter input inside [`VedEntityFilterBar`].
#[derive(Component)]
pub(crate) struct VedEntityFilterInput;
/// Marker on the `"×"` clear button inside [`VedEntityFilterBar`].
#[derive(Component)]
pub(crate) struct VedEntityFilterClearBtn;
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
    let (open_vis, open_display, collapsed_vis, collapsed_display) = if state.open {
        (
            Visibility::Visible,
            Display::Flex,
            Visibility::Hidden,
            Display::None,
        )
    } else {
        (
            Visibility::Hidden,
            Display::None,
            Visibility::Visible,
            Display::Flex,
        )
    };

    // 1. Collapsed Corner Pill (`120 FPS · F12` — clickable to expand VEd)
    commands
        .spawn((
            VedUiNode,
            VedCornerPill,
            UiWidgetButton,
            collapsed_vis,
            Node {
                display: collapsed_display,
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
                display: open_display,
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
                display: open_display,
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

            // Persistent Entity Filter Bar (isolated outside `VedDrawerBody` so typing never
            // despawns/respawns the input or rebuilds the inspector tree).
            let bar_ent = drawer
                .spawn((
                    VedEntityFilterBar,
                    Node {
                        display: if state.active_tab == VedTab::Entity {
                            Display::Flex
                        } else {
                            Display::None
                        },
                        width: percent(100),
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: px(4),
                        padding: UiRect::axes(px(6), px(4)),
                        border_radius: BorderRadius::all(px(4)),
                        border: UiRect::all(px(1)),
                        ..Default::default()
                    },
                    BackgroundColor(theme::BG_FIELD),
                    BorderColor::all(theme::BORDER),
                ))
                .id();
            let mut drawer_cmds = drawer.commands();
            drawer_cmds.spawn((
                ChildOf(bar_ent),
                Text::new("Filter:"),
                ved_font(11.0),
                TextColor(theme::TEXT_MUTED),
            ));
            drawer_cmds
                .queue_spawn_scene(bsn! { @FeathersTextInput })
                .insert((
                    ChildOf(bar_ent),
                    VedEntityFilterInput,
                    EditableText::new(state.entity_filter.as_str()),
                ));
            drawer_cmds
                .spawn((
                    ChildOf(bar_ent),
                    VedEntityFilterClearBtn,
                    UiWidgetButton,
                    Node {
                        display: if state.entity_filter.is_empty() {
                            Display::None
                        } else {
                            Display::Flex
                        },
                        padding: UiRect::axes(px(6), px(2)),
                        border_radius: BorderRadius::all(px(3)),
                        ..Default::default()
                    },
                    BackgroundColor(theme::BG_SURFACE),
                    Hovered::default(),
                    children![(
                        Text::new("×"),
                        ved_font(11.0),
                        TextColor(theme::TEXT_PRIMARY),
                    )],
                ))
                .observe(
                    |_ev: On<Activate>,
                     mut state: ResMut<VedState>,
                     mut q_input: Query<&mut EditableText, With<VedEntityFilterInput>>| {
                        state.entity_filter.clear();
                        for mut ed in &mut q_input {
                            if ed.value() != "" {
                                ed.queue_edit(TextEdit::SelectAll);
                                ed.queue_edit(TextEdit::Insert("".into()));
                            }
                        }
                    },
                );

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
                display: Display::None,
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
                            open_in_external_editor_in(
                                state.external_editor.as_deref(),
                                state.assets_root.as_deref(),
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
            display: Display::None,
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
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
    if *ved_focus != next_focus {
        *ved_focus = next_focus;
    }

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
        &'static mut Node,
    ),
    Or<(With<VedCornerPill>, With<VedTopPill>, With<VedDrawerRoot>)>,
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
    Or<(
        With<VedCornerText>,
        With<VedTopFpsText>,
        With<VedPlayBtnText>,
        With<VedDetachBtnText>,
        With<VedLkgText>,
    )>,
>;

type VedFilterBarQuery<'w, 's> = Query<
    'w,
    's,
    &'static mut Node,
    (
        With<VedEntityFilterBar>,
        Without<VedCornerPill>,
        Without<VedTopPill>,
        Without<VedDrawerRoot>,
    ),
>;

/// Handles the 6 global/overlay VEd hotkeys and syncs open/collapsed + tab highlight visuals.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_hotkeys_and_visibility(
    keys: Res<ButtonInput<KeyCode>>,
    ved_focus: Res<VedInputFocus>,
    mut state: ResMut<VedState>,
    mut transport: ResMut<SimTransport>,
    mut commands: Commands,
    mut vis_q: VedVisQuery,
    mut tab_btns: Query<(&VedTabBtn, &mut BackgroundColor)>,
    mut filter_bar_q: VedFilterBarQuery,
    mut last_visual: Local<Option<(bool, VedTab)>>,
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

    let cur_visual = (state.open, state.active_tab);
    if *last_visual == Some(cur_visual) {
        return;
    }
    let prev = *last_visual;
    *last_visual = Some(cur_visual);

    if prev.is_none_or(|(was_open, _)| was_open != state.open) {
        let (open_vis, open_display, collapsed_vis, collapsed_display) = if state.open {
            (
                Visibility::Visible,
                Display::Flex,
                Visibility::Hidden,
                Display::None,
            )
        } else {
            (
                Visibility::Hidden,
                Display::None,
                Visibility::Visible,
                Display::Flex,
            )
        };
        for (corner, top, drawer, mut vis, mut node) in &mut vis_q {
            let (target_vis, target_disp) = if corner.is_some() {
                (collapsed_vis, collapsed_display)
            } else if top.is_some() || drawer.is_some() {
                (open_vis, open_display)
            } else {
                continue;
            };
            if *vis != target_vis {
                *vis = target_vis;
            }
            if node.display != target_disp {
                node.display = target_disp;
            }
        }
    }

    if prev.is_none_or(|(_, prev_tab)| prev_tab != state.active_tab) {
        for (btn, mut bg) in &mut tab_btns {
            let target = if btn.0 == state.active_tab {
                theme::ACCENT_BLUE
            } else {
                theme::BG_FIELD
            };
            if bg.0 != target {
                bg.0 = target;
            }
        }
        let filter_display = if state.active_tab == VedTab::Entity {
            Display::Flex
        } else {
            Display::None
        };
        for mut node in &mut filter_bar_q {
            if node.display != filter_display {
                node.display = filter_display;
            }
        }
    }
}

#[derive(Default)]
struct Refresh10HzScratch {
    corner: String,
    fps: String,
    lkg: String,
}

/// Updates `10 Hz` telemetry, top-pill state labels, and the automatic `LKG Active` error banner.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
    mut lkg_banner: Query<(&mut Visibility, &mut Node), With<VedLkgBanner>>,
    mut scratch: Local<Refresh10HzScratch>,
    mut lkg_shown: Local<bool>,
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

    scratch.corner.clear();
    let _ = write!(&mut scratch.corner, "{:.0} FPS · F12", telemetry.fps);

    if state.open {
        scratch.fps.clear();
        let _ = write!(
            &mut scratch.fps,
            "{:.0} FPS · {:.1} ms",
            telemetry.fps, telemetry.frame_ms
        );
    }

    let play_str = if transport.paused {
        "Play (Space)"
    } else {
        "Pause (Space)"
    };
    let detach_str = if state.detach_cam {
        "Detach Cam (C)"
    } else {
        "Game Cam (C)"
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

    let has_lkg_failure = if let Some((path, lkg_active, diag)) = first_failure {
        let msg = diag.map_or("compile/load failed", |d| d.message.as_str());
        let tag = if lkg_active {
            "LKG Active"
        } else {
            "Load Failed"
        };
        if lkg_target.path != path {
            lkg_target.path.clear();
            lkg_target.path.push_str(path);
        }
        lkg_target.line = diag.and_then(|d| d.line);
        lkg_target.col = diag.and_then(|d| d.col);
        scratch.lkg.clear();
        match diag.and_then(|d| d.line.map(|l| (l, d.col))) {
            Some((l, Some(c))) => {
                let _ = write!(&mut scratch.lkg, "{tag} · {path}:{l}:{c} — {msg}");
            }
            Some((l, None)) => {
                let _ = write!(&mut scratch.lkg, "{tag} · {path}:{l} — {msg}");
            }
            None => {
                let _ = write!(&mut scratch.lkg, "{tag} · {path} — {msg}");
            }
        }
        true
    } else {
        false
    };

    for (corner, fps_t, play_t, detach_t, lkg_t, mut text) in &mut text_q {
        if corner.is_some() {
            if !state.open && text.0 != scratch.corner {
                text.0.clone_from(&scratch.corner);
            }
        } else if fps_t.is_some() {
            if state.open && text.0 != scratch.fps {
                text.0.clone_from(&scratch.fps);
            }
        } else if play_t.is_some() {
            if state.open && text.0 != play_str {
                text.0.clear();
                text.0.push_str(play_str);
            }
        } else if detach_t.is_some() {
            if state.open && text.0 != detach_str {
                text.0.clear();
                text.0.push_str(detach_str);
            }
        } else if lkg_t.is_some() && has_lkg_failure && text.0 != scratch.lkg {
            text.0.clone_from(&scratch.lkg);
        }
    }

    if *lkg_shown != has_lkg_failure {
        *lkg_shown = has_lkg_failure;
        let (lkg_vis, lkg_disp) = if has_lkg_failure {
            (Visibility::Visible, Display::Flex)
        } else {
            (Visibility::Hidden, Display::None)
        };
        for (mut v, mut n) in &mut lkg_banner {
            if *v != lkg_vis {
                *v = lkg_vis;
            }
            if n.display != lkg_disp {
                n.display = lkg_disp;
            }
        }
    }
}

/// Ticks transient toast notifications and opens/closes the clipboard fallback modal.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_update_toasts_and_clipboard(
    time: Res<Time>,
    mut commands: Commands,
    mut state: ResMut<VedState>,
    mut toast_vis: Query<(&mut Visibility, &mut Node), With<VedToastPill>>,
    mut toast_text: Query<&mut Text, With<VedToastText>>,
    clipboard_modals: Query<Entity, With<VedClipboardModal>>,
    mut toast_shown: Local<bool>,
) {
    // Fast path: read via `Deref` first so idle frames never trigger `VedState` change detection.
    if state.last_toast.is_none() && state.clipboard_fallback.is_none() {
        if *toast_shown {
            *toast_shown = false;
            for (mut v, mut n) in &mut toast_vis {
                if *v != Visibility::Hidden {
                    *v = Visibility::Hidden;
                }
                if n.display != Display::None {
                    n.display = Display::None;
                }
            }
        }
        return;
    }

    if state.last_toast.is_some() {
        let mut expired = false;
        if let Some((msg, rem)) = state.last_toast.as_mut() {
            *rem -= time.delta_secs();
            if *rem <= 0.0 {
                expired = true;
            } else {
                for mut t in &mut toast_text {
                    if t.0 != *msg {
                        t.0.clone_from(msg);
                    }
                }
                if !*toast_shown {
                    *toast_shown = true;
                    for (mut v, mut n) in &mut toast_vis {
                        if *v != Visibility::Visible {
                            *v = Visibility::Visible;
                        }
                        if n.display != Display::Flex {
                            n.display = Display::Flex;
                        }
                    }
                }
            }
        }
        if expired {
            state.last_toast = None;
            *toast_shown = false;
            for (mut v, mut n) in &mut toast_vis {
                if *v != Visibility::Hidden {
                    *v = Visibility::Hidden;
                }
                if n.display != Display::None {
                    n.display = Display::None;
                }
            }
        }
    } else if *toast_shown {
        *toast_shown = false;
        for (mut v, mut n) in &mut toast_vis {
            if *v != Visibility::Hidden {
                *v = Visibility::Hidden;
            }
            if n.display != Display::None {
                n.display = Display::None;
            }
        }
    }

    if state.clipboard_fallback.is_some()
        && let Some(snippet) = state.clipboard_fallback.take()
    {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VedPlugin;
    use bevy::asset::Assets;
    use bevy::input::ButtonState;
    use bevy::input::keyboard::{Key, KeyboardInput};
    use bevy::input::mouse::{MouseButtonInput, MouseScrollUnit, MouseWheel};
    use bevy::input::touch::TouchPhase;
    use bevy::input_focus::FocusCause;
    use bevy::time::TimeUpdateStrategy;
    use kalpa_runtime::KalpaModuleAsset;
    use kalpa_runtime::assets::PendingKratuReloads;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn send_key(app: &mut App, key_code: KeyCode, logical_key: Key, state: ButtonState) {
        app.world_mut()
            .resource_mut::<Messages<KeyboardInput>>()
            .write(KeyboardInput {
                key_code,
                logical_key,
                state,
                text: None,
                repeat: false,
                window: Entity::PLACEHOLDER,
            });
    }

    fn send_mouse_btn(app: &mut App, button: MouseButton, state: ButtonState) {
        app.world_mut()
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button,
                state,
                window: Entity::PLACEHOLDER,
            });
    }

    #[test]
    fn f12_and_backquote_toggle_overlay_visibility() {
        let mut app = crate::new_headless_ved_app(VedPlugin::default());
        app.update();

        let assert_vis = |app: &mut App, expected_open: bool| {
            assert_eq!(app.world().resource::<VedState>().open, expected_open);
            let mut q = app.world_mut().query::<(
                Option<&VedCornerPill>,
                Option<&VedTopPill>,
                Option<&VedDrawerRoot>,
                &Visibility,
            )>();
            let (mut corner_seen, mut top_seen, mut drawer_seen) = (false, false, false);
            for (c, t, d, vis) in q.iter(app.world()) {
                if c.is_some() {
                    corner_seen = true;
                    assert_eq!(
                        *vis,
                        if expected_open {
                            Visibility::Hidden
                        } else {
                            Visibility::Visible
                        }
                    );
                }
                if t.is_some() {
                    top_seen = true;
                    assert_eq!(
                        *vis,
                        if expected_open {
                            Visibility::Visible
                        } else {
                            Visibility::Hidden
                        }
                    );
                }
                if d.is_some() {
                    drawer_seen = true;
                    assert_eq!(
                        *vis,
                        if expected_open {
                            Visibility::Visible
                        } else {
                            Visibility::Hidden
                        }
                    );
                }
            }
            assert!(corner_seen && top_seen && drawer_seen);
        };

        assert_vis(&mut app, false);

        send_key(&mut app, KeyCode::F12, Key::F12, ButtonState::Pressed);
        app.update();
        assert_vis(&mut app, true);

        send_key(&mut app, KeyCode::F12, Key::F12, ButtonState::Released);
        app.update();
        assert_vis(&mut app, true);

        send_key(
            &mut app,
            KeyCode::Backquote,
            Key::Character("`".into()),
            ButtonState::Pressed,
        );
        app.update();
        assert_vis(&mut app, false);
    }

    #[test]
    fn hotkeys_control_transport_and_respect_open_and_text_focus() {
        let mut app = crate::new_headless_ved_app(VedPlugin::default());
        app.update();

        // Collapsed: Space & C should not alter SimTransport or detach_cam.
        send_key(&mut app, KeyCode::Space, Key::Space, ButtonState::Pressed);
        send_key(
            &mut app,
            KeyCode::KeyC,
            Key::Character("c".into()),
            ButtonState::Pressed,
        );
        app.update();
        assert!(!app.world().resource::<SimTransport>().paused);
        assert!(!app.world().resource::<VedState>().detach_cam);

        // Open VEd.
        send_key(&mut app, KeyCode::Space, Key::Space, ButtonState::Released);
        send_key(
            &mut app,
            KeyCode::KeyC,
            Key::Character("c".into()),
            ButtonState::Released,
        );
        send_key(&mut app, KeyCode::F12, Key::F12, ButtonState::Pressed);
        app.update();
        assert!(app.world().resource::<VedState>().open);

        // Space pauses, C detaches cam.
        send_key(&mut app, KeyCode::Space, Key::Space, ButtonState::Pressed);
        send_key(
            &mut app,
            KeyCode::KeyC,
            Key::Character("c".into()),
            ButtonState::Pressed,
        );
        app.update();
        assert!(app.world().resource::<SimTransport>().paused);
        assert!(app.world().resource::<VedState>().detach_cam);

        // Text input focus suppresses overlay hotkeys (Space / C / Period).
        let text_ent = app.world_mut().spawn(EditableText::new("abc")).id();
        app.world_mut()
            .resource_mut::<InputFocus>()
            .set(text_ent, FocusCause::Navigated);
        send_key(&mut app, KeyCode::Space, Key::Space, ButtonState::Released);
        app.update();
        send_key(&mut app, KeyCode::Space, Key::Space, ButtonState::Pressed);
        app.update();
        assert_eq!(
            *app.world().resource::<VedInputFocus>(),
            VedInputFocus::VedTextInput
        );
        assert!(app.world().resource::<SimTransport>().paused);
    }

    #[test]
    fn input_focus_three_state_arbitration_masks_snapshot() {
        let mut app = crate::new_headless_ved_app(VedPlugin {
            start_open: true,
            ..Default::default()
        });
        app.configure_sets(PreUpdate, KalpaInputSet.after(bevy::input::InputSystems));
        app.update();

        // 1. Game focus: InputSnapshot preserves keys, mouse buttons, scroll.
        send_key(
            &mut app,
            KeyCode::KeyW,
            Key::Character("w".into()),
            ButtonState::Pressed,
        );
        send_mouse_btn(&mut app, MouseButton::Left, ButtonState::Pressed);
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .write(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: 2.0,
                window: Entity::PLACEHOLDER,
                phase: TouchPhase::Moved,
            });
        app.update();
        assert_eq!(
            *app.world().resource::<VedInputFocus>(),
            VedInputFocus::Game
        );
        let snap = *app.world().resource::<InputSnapshot>();
        assert_ne!(snap.keys_down, [0; 4]);
        assert_ne!(snap.mouse_buttons, 0);
        assert_eq!(snap.scroll_delta[1], 2.0);

        // 2. VedHoverOrDrag via hovered visible VedUiNode: masks mouse & scroll, keeps keys.
        let hovered_node = app
            .world_mut()
            .spawn((VedUiNode, Visibility::Visible, Hovered(true)))
            .id();
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .write(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: 3.0,
                window: Entity::PLACEHOLDER,
                phase: TouchPhase::Moved,
            });
        app.update();
        assert_eq!(
            *app.world().resource::<VedInputFocus>(),
            VedInputFocus::VedHoverOrDrag
        );
        let snap_hover = *app.world().resource::<InputSnapshot>();
        assert_eq!(snap_hover.mouse_buttons, 0);
        assert_eq!(snap_hover.scroll_delta, [0.0, 0.0]);
        assert_ne!(snap_hover.keys_down, [0; 4]);

        // 3. VedHoverOrDrag via open && detach_cam: also masks keys_down & keys_just_pressed.
        app.world_mut().despawn(hovered_node);
        app.world_mut().resource_mut::<VedState>().detach_cam = true;
        app.update();
        assert_eq!(
            *app.world().resource::<VedInputFocus>(),
            VedInputFocus::VedHoverOrDrag
        );
        let snap_detach = *app.world().resource::<InputSnapshot>();
        assert_eq!(snap_detach.mouse_buttons, 0);
        assert_eq!(snap_detach.keys_down, [0; 4]);
        assert_eq!(snap_detach.keys_just_pressed, [0; 4]);

        // 4. VedTextInput: masks entire InputSnapshot to default.
        let text_ent = app.world_mut().spawn(EditableText::new("filter")).id();
        app.world_mut()
            .resource_mut::<InputFocus>()
            .set(text_ent, FocusCause::Navigated);
        app.update();
        assert_eq!(
            *app.world().resource::<VedInputFocus>(),
            VedInputFocus::VedTextInput
        );
        assert_eq!(
            *app.world().resource::<InputSnapshot>(),
            InputSnapshot::default()
        );
    }

    #[test]
    fn show_toast_displays_pill_and_expires_after_timer() {
        let mut app = crate::new_headless_ved_app(VedPlugin::default());
        app.update();

        show_toast(
            &mut app.world_mut().resource_mut::<VedState>(),
            "Copied POD",
        );
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            200,
        )));
        app.update();

        assert!(app.world().resource::<VedState>().last_toast.is_some());
        let mut pill_q = app
            .world_mut()
            .query_filtered::<&Visibility, With<VedToastPill>>();
        assert_eq!(
            *pill_q.single(app.world()).expect("toast pill"),
            Visibility::Visible
        );
        let mut txt_q = app
            .world_mut()
            .query_filtered::<&Text, With<VedToastText>>();
        assert_eq!(
            txt_q.single(app.world()).expect("toast text").0,
            "Copied POD"
        );

        // Advance past remaining 2.3s (Time<Virtual> caps single-frame delta at 250ms).
        for _ in 0..13 {
            app.update();
        }
        assert_eq!(app.world().resource::<VedState>().last_toast, None);
        let mut pill_q2 = app
            .world_mut()
            .query_filtered::<&Visibility, With<VedToastPill>>();
        assert_eq!(
            *pill_q2.single(app.world()).expect("toast pill"),
            Visibility::Hidden
        );
    }

    #[test]
    fn refresh_10hz_updates_telemetry_and_lkg_banner_from_kratu_asset_registry() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let temp_dir = std::env::temp_dir().join(format!("ved_lkg_test_{nanos}"));
        let _ = std::fs::create_dir_all(&temp_dir);

        let mut app = crate::new_headless_ved_app_with_asset_dir(VedPlugin::default(), &temp_dir);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            110,
        )));

        // Inject a valid `.kratu` module asset and mark it dirty so ModLifecycleFlush compiles & loads it.
        let valid_src = r#"
module ved::lkg_test;
resource Counter { n: i32 = 1 }
sys bump(c: &mut Counter) { c.n += 1; }
schedule Update { bump }
"#;
        let handle = {
            let mut assets = app.world_mut().resource_mut::<Assets<KalpaModuleAsset>>();
            assets.add(KalpaModuleAsset {
                path: "scripts/lkg_test.kratu".to_owned(),
                source: valid_src.to_owned(),
                imports: Vec::new(),
                dependencies: Vec::new(),
            })
        };
        let asset_id = handle.id();
        app.world_mut()
            .resource_mut::<PendingKratuReloads>()
            .mark_dirty(asset_id);
        app.update();
        app.update();

        assert!(
            !app.world()
                .resource::<KratuAssetRegistry>()
                .has_lkg_failure(),
            "valid script should load cleanly without LKG failure"
        );
        let tel = app.world().resource::<VedTelemetry>();
        assert!(tel.entity_count > 0);
        assert!(tel.archetype_count > 0);
        assert!(tel.fps > 0.0);

        let mut banner_vis_q = app
            .world_mut()
            .query_filtered::<&Visibility, With<VedLkgBanner>>();
        assert_eq!(
            *banner_vis_q.single(app.world()).expect("lkg banner"),
            Visibility::Hidden
        );

        // Now break the `.kratu` source and re-dirty to trigger LKG fallback + error banner.
        {
            let mut assets = app.world_mut().resource_mut::<Assets<KalpaModuleAsset>>();
            if let Some(mut asset) = assets.get_mut(asset_id) {
                asset.source = "module ved::lkg_test;\nsys broken( { ??? }\n".to_owned();
            }
        }
        app.world_mut()
            .resource_mut::<PendingKratuReloads>()
            .mark_dirty(asset_id);
        app.update();
        app.update();

        assert!(
            app.world()
                .resource::<KratuAssetRegistry>()
                .has_lkg_failure(),
            "broken edit should mark LKG failure in KratuAssetRegistry"
        );
        let mut banner_vis_q2 = app
            .world_mut()
            .query_filtered::<&Visibility, With<VedLkgBanner>>();
        assert_eq!(
            *banner_vis_q2.single(app.world()).expect("lkg banner"),
            Visibility::Visible
        );
        let mut banner_txt_q = app.world_mut().query_filtered::<&Text, With<VedLkgText>>();
        let banner_text = &banner_txt_q.single(app.world()).expect("lkg text").0;
        assert!(
            banner_text.contains("LKG Active") && banner_text.contains("scripts/lkg_test.kratu"),
            "unexpected banner text: {banner_text}"
        );
        let lkg_target = app.world().resource::<VedLatestLkgTarget>();
        assert_eq!(lkg_target.path, "scripts/lkg_test.kratu");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
