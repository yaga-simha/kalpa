#![forbid(unsafe_code)]
//! Opt-in `Detach Cam` (`C`) free-camera controller ordered after `kalpa_sync::sync_cameras`.

use std::collections::HashSet;
use std::f32::consts::FRAC_PI_2;

use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll, MouseButton, MouseScrollUnit,
};
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use kalpa_runtime::{CameraParams, KalpaDynamicSet, KalpaInputSet};

use crate::overlay::VedUiNode;
use crate::{VedInputFocus, VedState};

/// Maximum absolute camera pitch in radians (~89.4 degrees) to avoid gimbal lock.
const MAX_PITCH: f32 = FRAC_PI_2 - 0.01;
/// Minimum orbit distance (meters) from pivot.
const MIN_DISTANCE: f32 = 0.5;
/// Maximum orbit distance (meters) from pivot.
const MAX_DISTANCE: f32 = 500.0;
/// Default orbit distance (meters) when no valid distance can be inferred.
const DEFAULT_DISTANCE: f32 = 8.0;
/// Mouse look / orbit sensitivity in radians per pixel.
const ORBIT_SENSITIVITY: f32 = 0.005;
/// Pan sensitivity multiplier scaled by current orbit distance.
const PAN_SENSITIVITY: f32 = 0.0015;
/// Scroll-wheel zoom factor per line.
const ZOOM_SENSITIVITY: f32 = 0.12;
/// Base fly-through speed in meters per second.
const FLY_SPEED: f32 = 6.0;
/// Sprint multiplier when `Shift` is held during fly-through.
const SPRINT_MULTIPLIER: f32 = 2.5;

/// Marker component attached to VEd's opt-in detached editor camera.
#[derive(Component, Copy, Clone, Debug, Default)]
pub struct VedEditorCamera;

/// Orbit/fly camera state for VEd's opt-in `Detach Cam` (`C`) mode.
#[derive(Resource, Copy, Clone, Debug, PartialEq)]
pub(crate) struct DetachCamState {
    /// Whether `Detach Cam` was active on the previous frame (detects `false -> true` transitions).
    pub(crate) active_last_frame: bool,
    /// Orbit focal point in world space.
    pub(crate) pivot: Vec3,
    /// Camera yaw in radians (`YXZ` Euler convention).
    pub(crate) yaw: f32,
    /// Camera pitch in radians (`YXZ` Euler convention, clamped within `±MAX_PITCH`).
    pub(crate) pitch: f32,
    /// Distance in meters from `pivot` to camera position (clamped `>= 0.5`).
    pub(crate) distance: f32,
}

impl Default for DetachCamState {
    fn default() -> Self {
        Self {
            active_last_frame: false,
            pivot: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: DEFAULT_DISTANCE,
        }
    }
}

impl DetachCamState {
    /// Initializes `(pivot, yaw, pitch, distance)` so `VedEditorCamera` matches `cam_gt`'s pose.
    pub(crate) fn init_from_pose(&mut self, cam_gt: &GlobalTransform) {
        let (_, cam_rot, cam_pos) = cam_gt.to_scale_rotation_translation();
        let (yaw, pitch, _) = cam_rot.to_euler(EulerRot::YXZ);
        let pitch = pitch.clamp(-MAX_PITCH, MAX_PITCH);
        let distance = if cam_pos.is_finite() {
            cam_pos.length().clamp(2.0, 20.0)
        } else {
            DEFAULT_DISTANCE
        };
        let forward = orbit_rotation(yaw, pitch) * Vec3::NEG_Z;
        let pos = if cam_pos.is_finite() {
            cam_pos
        } else {
            Vec3::new(0.0, 2.0, distance)
        };
        self.yaw = yaw;
        self.pitch = pitch;
        self.distance = distance;
        self.pivot = pos + forward * distance;
    }

    /// Computes the camera world [`Transform`] from `(pivot, yaw, pitch, distance)`.
    pub(crate) fn camera_transform(&self) -> Transform {
        let rot = orbit_rotation(self.yaw, self.pitch);
        let forward = rot * Vec3::NEG_Z;
        Transform {
            translation: self.pivot - forward * self.distance,
            rotation: rot,
            scale: Vec3::ONE,
        }
    }

    /// Computes the current camera world position from `(pivot, yaw, pitch, distance)`.
    pub(crate) fn camera_translation(&self) -> Vec3 {
        let rot = orbit_rotation(self.yaw, self.pitch);
        let forward = rot * Vec3::NEG_Z;
        self.pivot - forward * self.distance
    }
}

/// Tracks non-editor camera entities whose `Camera::is_active` was suppressed during `Detach Cam`.
#[derive(Resource, Default, Debug)]
struct VedDisabledCameras {
    previously_active: HashSet<Entity>,
}

/// Builds a `YXZ` camera orientation quaternion from `yaw` and `pitch`.
#[inline]
pub(crate) fn orbit_rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_euler(EulerRot::YXZ, yaw, pitch.clamp(-MAX_PITCH, MAX_PITCH), 0.0)
}

/// Registers VEd's `Detach Cam` resource and `PreUpdate` / `Last` systems.
pub(crate) fn register(app: &mut App) {
    app.init_resource::<DetachCamState>()
        .init_resource::<VedDisabledCameras>()
        .add_systems(
            PreUpdate,
            ved_handle_detach_cam_input
                .after(KalpaInputSet)
                .before(KalpaDynamicSet),
        )
        .add_systems(Last, ved_apply_detach_camera);
}

type GameCamerasQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Camera,
        &'static GlobalTransform,
        Option<&'static Camera3d>,
    ),
    (Without<VedEditorCamera>, Without<IsDefaultUiCamera>),
>;

/// Initializes `VedEditorCamera` on `false -> true` transitions and applies orbit/pan/zoom/focus/fly controls.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_handle_detach_cam_input(
    mut commands: Commands,
    time: Option<Res<Time>>,
    state: Res<VedState>,
    focus: Res<VedInputFocus>,
    mut detach: ResMut<DetachCamState>,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    mouse_motion: Option<Res<AccumulatedMouseMotion>>,
    mouse_scroll: Option<Res<AccumulatedMouseScroll>>,
    ui_nodes: Query<(&Hovered, &Visibility), With<VedUiNode>>,
    game_cameras: GameCamerasQuery,
    selected_gt: Query<&GlobalTransform, Without<VedEditorCamera>>,
    mut editor_cams: Query<(&mut Transform, &mut Camera), With<VedEditorCamera>>,
) {
    let active_now = state.open && state.detach_cam;
    if !active_now {
        if detach.active_last_frame {
            detach.active_last_frame = false;
        }
        return;
    }

    if !detach.active_last_frame {
        if let Some((_, _, cam_gt, _)) = game_cameras
            .iter()
            .find(|(_, cam, _, c3d)| cam.is_active && c3d.is_some())
            .or_else(|| game_cameras.iter().find(|(_, cam, _, _)| cam.is_active))
        {
            detach.init_from_pose(cam_gt);
        }
        detach.active_last_frame = true;

        let tf = detach.camera_transform();
        if let Some((mut existing_tf, mut existing_cam)) = editor_cams.iter_mut().next() {
            *existing_tf = tf;
            existing_cam.is_active = true;
        } else {
            commands.spawn((
                VedEditorCamera,
                Camera3d::default(),
                Camera {
                    is_active: true,
                    ..Default::default()
                },
                tf,
            ));
        }
        return;
    }

    if *focus == VedInputFocus::VedTextInput {
        return;
    }

    // Focus selected entity (`F`) works even if the pointer is still over the Entity picker.
    if let Some(ref keys) = keys
        && keys.just_pressed(KeyCode::KeyF)
        && let Some(selected) = state.selected
        && let Ok(gt) = selected_gt.get(selected)
    {
        detach.pivot = gt.translation();
    }

    let ui_hovered = state.active_drag_widget.is_some()
        || ui_nodes
            .iter()
            .any(|(h, vis)| h.0 && *vis != Visibility::Hidden);

    if !ui_hovered {
        let shift_held = keys
            .as_ref()
            .is_some_and(|k| k.pressed(KeyCode::ShiftLeft) || k.pressed(KeyCode::ShiftRight));
        let motion_delta = mouse_motion.as_ref().map_or(Vec2::ZERO, |m| m.delta);
        let mmb = mouse_buttons
            .as_ref()
            .is_some_and(|b| b.pressed(MouseButton::Middle));
        let rmb = mouse_buttons
            .as_ref()
            .is_some_and(|b| b.pressed(MouseButton::Right));

        // 1. Scroll zoom (`>= 0.5 m`).
        if let Some(ref scroll) = mouse_scroll
            && scroll.delta.y != 0.0
        {
            let line_delta = match scroll.unit {
                MouseScrollUnit::Line => scroll.delta.y,
                MouseScrollUnit::Pixel => scroll.delta.y * 0.05,
            };
            let factor = (1.0 - line_delta * ZOOM_SENSITIVITY).clamp(0.2, 2.0);
            detach.distance = (detach.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
        }

        // 2. MMB orbit / Shift+MMB pan.
        if mmb && motion_delta != Vec2::ZERO {
            if shift_held {
                let rot = orbit_rotation(detach.yaw, detach.pitch);
                let right = rot * Vec3::X;
                let up = rot * Vec3::Y;
                let pan_scale = detach.distance * PAN_SENSITIVITY;
                detach.pivot += (-right * motion_delta.x + up * motion_delta.y) * pan_scale;
            } else {
                detach.yaw -= motion_delta.x * ORBIT_SENSITIVITY;
                detach.pitch = (detach.pitch - motion_delta.y * ORBIT_SENSITIVITY)
                    .clamp(-MAX_PITCH, MAX_PITCH);
            }
        }

        // 3. RMB + W/A/S/D/Q/E (+ Shift sprint) fly-through moving both camera and pivot.
        if rmb {
            let mut cam_pos = detach.camera_translation();
            if motion_delta != Vec2::ZERO {
                detach.yaw -= motion_delta.x * ORBIT_SENSITIVITY;
                detach.pitch = (detach.pitch - motion_delta.y * ORBIT_SENSITIVITY)
                    .clamp(-MAX_PITCH, MAX_PITCH);
            }
            let rot = orbit_rotation(detach.yaw, detach.pitch);
            let forward = rot * Vec3::NEG_Z;
            let right = rot * Vec3::X;

            if let Some(ref keys) = keys {
                let mut move_dir = Vec3::ZERO;
                if keys.pressed(KeyCode::KeyW) {
                    move_dir += forward;
                }
                if keys.pressed(KeyCode::KeyS) {
                    move_dir -= forward;
                }
                if keys.pressed(KeyCode::KeyD) {
                    move_dir += right;
                }
                if keys.pressed(KeyCode::KeyA) {
                    move_dir -= right;
                }
                if keys.pressed(KeyCode::KeyE) {
                    move_dir += Vec3::Y;
                }
                if keys.pressed(KeyCode::KeyQ) {
                    move_dir -= Vec3::Y;
                }
                if move_dir != Vec3::ZERO {
                    let speed = FLY_SPEED * if shift_held { SPRINT_MULTIPLIER } else { 1.0 };
                    let dt = time.as_ref().map_or(0.0, |t| t.delta_secs());
                    cam_pos += move_dir.normalize() * speed * dt;
                }
            }
            detach.pivot = cam_pos + forward * detach.distance;
        }
    }

    let tf = detach.camera_transform();
    for (mut existing_tf, _) in &mut editor_cams {
        *existing_tf = tf;
    }
}

/// Applies `Detach Cam` camera activation strictly in `Last` (after `PostUpdate::sync_cameras`).
///
/// While `state.open && state.detach_cam`, activates [`VedEditorCamera`] and disables non-editor
/// cameras (recording disabled entities so reattaching restores `CameraParams::active` or prior
/// active state cleanly).
type DetachGameCamsQuery<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static mut Camera, Option<&'static CameraParams>),
    (Without<VedEditorCamera>, Without<IsDefaultUiCamera>),
>;

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn ved_apply_detach_camera(
    state: Res<VedState>,
    mut disabled: ResMut<VedDisabledCameras>,
    mut editor_cams: Query<&mut Camera, With<VedEditorCamera>>,
    mut game_cams: DetachGameCamsQuery,
    mut was_active: Local<bool>,
) {
    let active_now = state.open && state.detach_cam;
    if !active_now && !*was_active && disabled.previously_active.is_empty() {
        return;
    }
    *was_active = active_now;
    if active_now {
        for mut cam in &mut editor_cams {
            if !cam.is_active {
                cam.is_active = true;
            }
        }
        for (entity, mut cam, _) in &mut game_cams {
            if cam.is_active {
                disabled.previously_active.insert(entity);
                cam.is_active = false;
            }
        }
    } else {
        for mut cam in &mut editor_cams {
            if cam.is_active {
                cam.is_active = false;
            }
        }
        if !disabled.previously_active.is_empty() {
            for entity in disabled.previously_active.drain() {
                if let Ok((_, mut cam, opt_cp)) = game_cams.get_mut(entity) {
                    cam.is_active = opt_cp.is_none_or(|cp| cp.active != 0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VedInputFocus, VedState};

    #[test]
    fn init_from_pose_preserves_world_position_and_rotation() {
        let mut detach = DetachCamState::default();
        let cam_tf = Transform::from_xyz(0.0, 3.4, 6.5).looking_at(Vec3::ZERO, Vec3::Y);
        let gt = GlobalTransform::from(cam_tf);

        detach.init_from_pose(&gt);
        let rebuilt = detach.camera_transform();

        assert!(
            rebuilt.translation.distance(cam_tf.translation) < 1e-4,
            "expected {}, got {}",
            cam_tf.translation,
            rebuilt.translation
        );
        let fwd_expected = cam_tf.rotation * Vec3::NEG_Z;
        let fwd_actual = rebuilt.rotation * Vec3::NEG_Z;
        assert!(
            fwd_expected.distance(fwd_actual) < 1e-4,
            "expected forward {fwd_expected}, got {fwd_actual}"
        );
    }

    #[test]
    fn orbit_pitch_clamps_and_distance_moves_along_forward() {
        let state = DetachCamState {
            active_last_frame: true,
            pivot: Vec3::new(1.0, 2.0, 3.0),
            yaw: 0.0,
            pitch: 10.0, // beyond MAX_PITCH; orbit_rotation clamps it
            distance: 5.0,
        };
        let tf = state.camera_transform();
        assert!((tf.translation.distance(state.pivot) - 5.0).abs() < 1e-4);

        let fwd = tf.rotation * Vec3::NEG_Z;
        assert!(fwd.dot((state.pivot - tf.translation).normalize()) > 0.999);
    }

    #[test]
    fn detach_and_reattach_restores_game_cameras_respecting_camera_params() {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<VedInputFocus>()
            .init_resource::<VedState>()
            .init_resource::<DetachCamState>()
            .init_resource::<VedDisabledCameras>()
            .add_systems(PreUpdate, ved_handle_detach_cam_input)
            .add_systems(Last, ved_apply_detach_camera);

        let cam_with_params = app
            .world_mut()
            .spawn((
                Camera {
                    is_active: true,
                    ..Default::default()
                },
                CameraParams {
                    active: 1,
                    ..Default::default()
                },
                Transform::from_xyz(0.0, 3.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
                GlobalTransform::from(
                    Transform::from_xyz(0.0, 3.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
                ),
            ))
            .id();

        let inactive_cam = app
            .world_mut()
            .spawn((
                Camera {
                    is_active: false,
                    ..Default::default()
                },
                Transform::default(),
                GlobalTransform::default(),
            ))
            .id();

        // 1. Transition false -> true while VEd is open.
        {
            let mut ved = app.world_mut().resource_mut::<VedState>();
            ved.open = true;
            ved.detach_cam = true;
        }
        app.update();

        assert!(app.world().resource::<DetachCamState>().active_last_frame);
        let (editor_cam_ent, editor_active) = {
            let mut q = app
                .world_mut()
                .query_filtered::<(Entity, &Camera), With<VedEditorCamera>>();
            let (e, c) = q
                .single(app.world())
                .expect("VedEditorCamera should be spawned");
            (e, c.is_active)
        };
        assert!(editor_active);
        assert!(
            !app.world()
                .get::<Camera>(cam_with_params)
                .expect("game camera")
                .is_active
        );
        assert!(
            !app.world()
                .get::<Camera>(inactive_cam)
                .expect("inactive camera")
                .is_active
        );

        // 2. Simulate CameraParams::active toggled off while detached; reattach must respect it.
        app.world_mut()
            .get_mut::<CameraParams>(cam_with_params)
            .expect("CameraParams")
            .active = 0;
        app.world_mut().resource_mut::<VedState>().detach_cam = false;
        app.update();

        assert!(!app.world().resource::<DetachCamState>().active_last_frame);
        assert!(
            !app.world()
                .get::<Camera>(editor_cam_ent)
                .expect("editor cam")
                .is_active
        );
        assert!(
            !app.world()
                .get::<Camera>(cam_with_params)
                .expect("game camera disabled by CameraParams::active = 0")
                .is_active
        );

        // 3. Re-enable CameraParams::active = 1, detach again, then collapse VEd (!state.open).
        app.world_mut()
            .get_mut::<CameraParams>(cam_with_params)
            .expect("CameraParams")
            .active = 1;
        app.world_mut()
            .get_mut::<Camera>(cam_with_params)
            .expect("Camera")
            .is_active = true;
        {
            let mut ved = app.world_mut().resource_mut::<VedState>();
            ved.open = true;
            ved.detach_cam = true;
        }
        app.update();
        assert!(
            !app.world()
                .get::<Camera>(cam_with_params)
                .expect("suppressed while detached")
                .is_active
        );

        app.world_mut().resource_mut::<VedState>().open = false;
        app.update();

        assert!(
            !app.world()
                .get::<Camera>(editor_cam_ent)
                .expect("editor cam disabled when VEd collapsed")
                .is_active
        );
        assert!(
            app.world()
                .get::<Camera>(cam_with_params)
                .expect("game camera restored on VEd collapse")
                .is_active
        );
        assert!(
            !app.world()
                .get::<Camera>(inactive_cam)
                .expect("inactive camera stays inactive")
                .is_active
        );
    }

    #[test]
    fn key_f_frames_selected_entity_pivot() {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<VedInputFocus>()
            .init_resource::<VedState>()
            .init_resource::<DetachCamState>()
            .init_resource::<VedDisabledCameras>()
            .add_systems(PreUpdate, ved_handle_detach_cam_input);

        let target = app
            .world_mut()
            .spawn(GlobalTransform::from_xyz(12.0, 4.0, -7.0))
            .id();
        {
            let mut ved = app.world_mut().resource_mut::<VedState>();
            ved.open = true;
            ved.detach_cam = true;
            ved.selected = Some(target);
        }
        app.update();

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();

        let detach = app.world().resource::<DetachCamState>();
        assert_eq!(detach.pivot, Vec3::new(12.0, 4.0, -7.0));
    }

    #[test]
    fn detach_preserves_default_ui_camera() {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<VedInputFocus>()
            .init_resource::<VedState>()
            .init_resource::<DetachCamState>()
            .init_resource::<VedDisabledCameras>()
            .add_systems(PreUpdate, ved_handle_detach_cam_input)
            .add_systems(Last, ved_apply_detach_camera);

        let game_cam = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                Camera {
                    is_active: true,
                    ..Default::default()
                },
                Transform::from_xyz(0.0, 4.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
                GlobalTransform::from(
                    Transform::from_xyz(0.0, 4.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
                ),
            ))
            .id();

        let ui_cam = app
            .world_mut()
            .spawn((
                Camera2d,
                Camera {
                    order: 100,
                    is_active: true,
                    ..Default::default()
                },
                GlobalTransform::default(),
                IsDefaultUiCamera,
            ))
            .id();

        {
            let mut ved = app.world_mut().resource_mut::<VedState>();
            ved.open = true;
            ved.detach_cam = true;
        }
        app.update();

        assert!(
            !app.world()
                .get::<Camera>(game_cam)
                .expect("3d game camera")
                .is_active,
            "3D game camera should be suppressed while detached"
        );
        assert!(
            app.world()
                .get::<Camera>(ui_cam)
                .expect("default ui camera")
                .is_active,
            "IsDefaultUiCamera overlay camera must stay active during Detach Cam"
        );

        app.world_mut().resource_mut::<VedState>().detach_cam = false;
        app.update();

        assert!(
            app.world()
                .get::<Camera>(game_cam)
                .expect("3d game camera restored")
                .is_active,
            "3D game camera should restore on reattach"
        );
        assert!(
            app.world()
                .get::<Camera>(ui_cam)
                .expect("default ui camera")
                .is_active,
            "IsDefaultUiCamera overlay camera must remain active on reattach"
        );
    }

    fn new_camera_test_app() -> App {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<VedInputFocus>()
            .init_resource::<VedState>()
            .init_resource::<DetachCamState>()
            .init_resource::<VedDisabledCameras>()
            .add_systems(PreUpdate, ved_handle_detach_cam_input)
            .add_systems(Last, ved_apply_detach_camera);
        {
            let mut ved = app.world_mut().resource_mut::<VedState>();
            ved.open = true;
            ved.detach_cam = true;
        }
        app.update();
        app
    }

    #[test]
    fn mmb_orbit_updates_yaw_and_clamps_pitch() {
        let mut app = new_camera_test_app();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Middle);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(100.0, -5000.0);
        app.update();

        let detach = app.world().resource::<DetachCamState>();
        assert!((detach.yaw - (-100.0 * ORBIT_SENSITIVITY)).abs() < 1e-5);
        assert!((detach.pitch - MAX_PITCH).abs() < 1e-5);
    }

    #[test]
    fn shift_mmb_pans_pivot_proportional_to_distance() {
        let mut app = new_camera_test_app();
        app.world_mut().resource_mut::<DetachCamState>().distance = 10.0;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ShiftLeft);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Middle);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(20.0, 10.0);
        app.update();

        let detach = app.world().resource::<DetachCamState>();
        let expected_x = -20.0 * 10.0 * PAN_SENSITIVITY;
        let expected_y = 10.0 * 10.0 * PAN_SENSITIVITY;
        assert!((detach.pivot.x - expected_x).abs() < 1e-4);
        assert!((detach.pivot.y - expected_y).abs() < 1e-4);
    }

    #[test]
    fn scroll_zoom_clamps_distance_for_line_and_pixel_units() {
        let mut app = new_camera_test_app();
        {
            let mut scroll = app.world_mut().resource_mut::<AccumulatedMouseScroll>();
            scroll.unit = MouseScrollUnit::Line;
            scroll.delta = Vec2::new(0.0, 50.0);
        }
        for _ in 0..10 {
            app.update();
        }
        assert!((app.world().resource::<DetachCamState>().distance - MIN_DISTANCE).abs() < 1e-5);

        {
            let mut scroll = app.world_mut().resource_mut::<AccumulatedMouseScroll>();
            scroll.unit = MouseScrollUnit::Pixel;
            scroll.delta = Vec2::new(0.0, -2000.0);
        }
        for _ in 0..10 {
            app.update();
        }
        assert!((app.world().resource::<DetachCamState>().distance - MAX_DISTANCE).abs() < 1e-5);
    }

    #[test]
    fn rmb_wasd_qe_sprint_fly_moves_camera_and_pivot() {
        let mut app = new_camera_test_app();
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(0.5));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::KeyW);
            keys.press(KeyCode::ShiftLeft);
        }
        let start_pivot = app.world().resource::<DetachCamState>().pivot;
        app.update();

        let detach = app.world().resource::<DetachCamState>();
        let delta = detach.pivot - start_pivot;
        let expected_dist = FLY_SPEED * SPRINT_MULTIPLIER * 0.5;
        assert!(
            (delta.z - (-expected_dist)).abs() < 1e-3,
            "expected z delta -{expected_dist}, got {delta:?}"
        );
    }

    #[test]
    fn ui_hover_and_text_focus_gate_detach_cam_controls() {
        let mut app = new_camera_test_app();
        let target = app
            .world_mut()
            .spawn(GlobalTransform::from_xyz(3.0, 4.0, 5.0))
            .id();
        app.world_mut().resource_mut::<VedState>().selected = Some(target);
        app.world_mut()
            .spawn((VedUiNode, Visibility::Visible, Hovered(true)));

        // Hovered UI blocks MMB orbit/scroll, but KeyF still frames selected.
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Middle);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(80.0, 40.0);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();

        let detach = app.world().resource::<DetachCamState>();
        assert_eq!(detach.yaw, 0.0);
        assert_eq!(detach.pivot, Vec3::new(3.0, 4.0, 5.0));

        // VedTextInput blocks even KeyF.
        let other = app
            .world_mut()
            .spawn(GlobalTransform::from_xyz(-9.0, 0.0, 0.0))
            .id();
        app.world_mut().resource_mut::<VedState>().selected = Some(other);
        *app.world_mut().resource_mut::<VedInputFocus>() = VedInputFocus::VedTextInput;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset(KeyCode::KeyF);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();
        assert_eq!(
            app.world().resource::<DetachCamState>().pivot,
            Vec3::new(3.0, 4.0, 5.0)
        );
    }

    #[test]
    fn init_from_pose_handles_non_finite_position() {
        let mut detach = DetachCamState::default();
        let nan_gt = GlobalTransform::from(Transform::from_xyz(f32::NAN, 0.0, 0.0));
        detach.init_from_pose(&nan_gt);
        assert_eq!(detach.distance, DEFAULT_DISTANCE);
        assert!(detach.pivot.is_finite());
        assert!(detach.camera_translation().is_finite());
    }
}
