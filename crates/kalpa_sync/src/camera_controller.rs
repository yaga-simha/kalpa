//! Camera controller synchronization (`bevy_camera_controller`).
#![forbid(unsafe_code)]

use core::time::Duration;

use bevy_camera_controller::free_camera::FreeCamera;
use bevy_camera_controller::pan_orbit_camera::prelude::PanOrbitCamera;
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_math::Vec2;

use crate::sync_util::{mutate_contiguous_at, table_has_changes};

/// Free-fly WASD + mouse-look camera parameters (`24 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`FreeCamera`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct FlyCamParams {
    /// Mouse pitch/yaw sensitivity multiplier (default `0.2`).
    pub sensitivity: f32,
    /// Base walk translation speed (default `5.0`).
    pub walk_speed: f32,
    /// Sprint translation speed (default `15.0`).
    pub run_speed: f32,
    /// Exponential mouse-wheel speed scaling factor (default `0.04879016`).
    pub scroll_factor: f32,
    /// Exponential velocity damping friction (default `40.0`).
    pub friction: f32,
    /// Non-zero enables [`FreeCamera`] (`0` = removes [`FreeCamera`]).
    pub enabled: u8,
    /// Explicit zero padding (`24 B`).
    pub _pad: [u8; 3],
}

impl Default for FlyCamParams {
    fn default() -> Self {
        Self {
            sensitivity: 0.2,
            walk_speed: 5.0,
            run_speed: 15.0,
            scroll_factor: 0.048_790_16,
            friction: 40.0,
            enabled: 1,
            _pad: [0; 3],
        }
    }
}

/// Pan/orbit/zoom camera controller parameters (`28 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`PanOrbitCamera`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct PanOrbitParams {
    /// Orbit X/Y sensitivity multiplier (default `[1.0, 1.0]`).
    pub orbit_sensitivity: [f32; 2],
    /// Zoom sensitivity multiplier (default `1.0`).
    pub zoom_sensitivity: f32,
    /// Minimum world-units per pixel zoom limit (default `1e-6`).
    pub min_zoom: f32,
    /// Maximum world-units per pixel zoom limit (default `1e6`).
    pub max_zoom: f32,
    /// Orbit input smoothing window in milliseconds (default `30.0`).
    pub smoothing_ms: f32,
    /// Non-zero enables pan/orbit/zoom controller (`0` = disables all motion).
    pub enabled: u8,
    /// Non-zero allows panning (`1` = enabled).
    pub allow_pan: u8,
    /// Non-zero allows orbiting (`1` = enabled).
    pub allow_orbit: u8,
    /// Non-zero allows zooming (`1` = enabled).
    pub allow_zoom: u8,
}

impl Default for PanOrbitParams {
    fn default() -> Self {
        Self {
            orbit_sensitivity: [1.0, 1.0],
            zoom_sensitivity: 1.0,
            min_zoom: 1e-6,
            max_zoom: 1e6,
            smoothing_ms: 30.0,
            enabled: 1,
            allow_pan: 1,
            allow_orbit: 1,
            allow_zoom: 1,
        }
    }
}

/// Minimum finite world-units-per-pixel zoom limit.
const MIN_ZOOM_FLOOR: f32 = 1e-9;
/// Default upper zoom limit when script supplies a non-finite `max_zoom`.
const DEFAULT_MAX_ZOOM: f32 = 1e6;
/// Maximum finite camera smoothing window in milliseconds (`60 s`).
const MAX_SMOOTHING_MS: f32 = 60_000.0;

#[inline]
fn apply_pan_orbit_fields(poc: &mut PanOrbitCamera, pp: &PanOrbitParams, active: bool) {
    poc.sensitivity.orbit = Vec2::from_array(pp.orbit_sensitivity);
    poc.sensitivity.zoom = pp.zoom_sensitivity;
    let min_zoom = if pp.min_zoom.is_finite() {
        pp.min_zoom.max(MIN_ZOOM_FLOOR)
    } else {
        MIN_ZOOM_FLOOR
    };
    let max_zoom = if pp.max_zoom.is_finite() {
        pp.max_zoom.max(min_zoom)
    } else {
        DEFAULT_MAX_ZOOM.max(min_zoom)
    };
    poc.zoom_limits.min_size_per_pixel = min_zoom as f64;
    poc.zoom_limits.max_size_per_pixel = max_zoom as f64;
    let ms = if pp.smoothing_ms.is_finite() {
        pp.smoothing_ms.clamp(0.0, MAX_SMOOTHING_MS)
    } else {
        0.0
    };
    poc.smoothing.orbit = Duration::try_from_secs_f32(ms / 1000.0).unwrap_or(Duration::ZERO);
    poc.smoothing.pan = Duration::try_from_secs_f32(ms / 3000.0).unwrap_or(Duration::ZERO);
    poc.smoothing.zoom = Duration::try_from_secs_f32(ms / 500.0).unwrap_or(Duration::ZERO);
    poc.enabled_motion.pan = active && pp.allow_pan != 0;
    poc.enabled_motion.orbit = active && pp.allow_orbit != 0;
    poc.enabled_motion.zoom = active && pp.allow_zoom != 0;
}

/// Bundled `SystemParam` for free-fly and pan/orbit camera controller synchronization.
#[derive(SystemParam)]
pub(crate) struct CameraControllerSyncParams<'w, 's> {
    fly_cams: Query<
        'w,
        's,
        (
            Entity,
            Ref<'static, FlyCamParams>,
            Option<&'static mut FreeCamera>,
        ),
    >,
    pan_orbits: Query<
        'w,
        's,
        (
            Entity,
            Ref<'static, PanOrbitParams>,
            Option<&'static mut PanOrbitCamera>,
        ),
    >,
}

impl CameraControllerSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        if let Ok(iter) = self.fly_cams.contiguous_iter_mut() {
            for (entities, fp_ref, mut existing_opt) in iter {
                let (fps, ticks) = ContiguousRef::split(fp_ref);
                if !table_has_changes(&ticks) {
                    continue;
                }
                let changed = ticks.changed();
                let last_run = ticks.last_run();
                let this_run = ticks.this_run();
                for i in 0..fps.len() {
                    if !changed[i].is_newer_than(last_run, this_run) {
                        continue;
                    }
                    let entity = entities[i];
                    let fp = &fps[i];
                    if fp.enabled == 0 {
                        if existing_opt.is_some() {
                            commands.entity(entity).try_remove::<FreeCamera>();
                        }
                        continue;
                    }
                    if let Some(ref mut fcs) = existing_opt {
                        mutate_contiguous_at(fcs, i, |fc| {
                            fc.sensitivity = fp.sensitivity;
                            fc.walk_speed = fp.walk_speed;
                            fc.run_speed = fp.run_speed;
                            fc.scroll_factor = fp.scroll_factor;
                            fc.friction = fp.friction;
                        });
                    } else {
                        commands.entity(entity).insert(FreeCamera {
                            sensitivity: fp.sensitivity,
                            walk_speed: fp.walk_speed,
                            run_speed: fp.run_speed,
                            scroll_factor: fp.scroll_factor,
                            friction: fp.friction,
                            ..Default::default()
                        });
                    }
                }
            }
        }

        if let Ok(iter) = self.pan_orbits.contiguous_iter_mut() {
            for (entities, pp_ref, mut existing_opt) in iter {
                let (pps, ticks) = ContiguousRef::split(pp_ref);
                if !table_has_changes(&ticks) {
                    continue;
                }
                let changed = ticks.changed();
                let last_run = ticks.last_run();
                let this_run = ticks.this_run();
                for i in 0..pps.len() {
                    if !changed[i].is_newer_than(last_run, this_run) {
                        continue;
                    }
                    let entity = entities[i];
                    let pp = &pps[i];
                    let active = pp.enabled != 0;
                    if !active && existing_opt.is_none() {
                        continue;
                    }
                    if let Some(ref mut pocs) = existing_opt {
                        mutate_contiguous_at(pocs, i, |poc| {
                            apply_pan_orbit_fields(poc, pp, active)
                        });
                    } else {
                        let mut poc = PanOrbitCamera::default();
                        apply_pan_orbit_fields(&mut poc, pp, active);
                        commands.entity(entity).insert(poc);
                    }
                }
            }
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<FlyCamParams>() == 24);
    assert!(core::mem::align_of::<FlyCamParams>() == 4);
    assert!(core::mem::size_of::<PanOrbitParams>() == 28);
    assert!(core::mem::align_of::<PanOrbitParams>() == 4);
};
