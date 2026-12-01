//! Post-processing, atmospheric scattering sky IBL, & distance fog synchronization (`bevy_post_process`).
#![forbid(unsafe_code)]

#[cfg(feature = "bevy_pbr")]
use bevy_asset::{Assets, Handle};
#[cfg(feature = "bevy_pbr")]
use bevy_camera::{Camera, Camera3d, Exposure};
use bevy_core_pipeline::tonemapping::Tonemapping;
#[cfg(not(feature = "bevy_pbr"))]
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
#[cfg(feature = "bevy_pbr")]
use bevy_light::{
    Atmosphere, AtmosphereEnvironmentMapLight, atmosphere::ScatteringMedium,
};
#[cfg(feature = "bevy_pbr")]
use bevy_math::Vec3;
#[cfg(feature = "bevy_pbr")]
use bevy_pbr::{AtmosphereSettings, DistanceFog, FogFalloff};
use bevy_post_process::bloom::{Bloom, BloomPrefilter};
#[cfg(feature = "bevy_pbr")]
use bevy_transform::components::{GlobalTransform, Transform};

#[cfg(feature = "bevy_pbr")]
use crate::linear_rgba_color;
#[cfg(not(feature = "bevy_pbr"))]
use crate::sync_util::{mutate_contiguous_at, table_has_changes};

/// Internal marker tagging the managed Bevy [`Atmosphere`] world entity spawned when any camera
/// activates [`PostProcessParams::sky_mode`].
#[cfg(feature = "bevy_pbr")]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KalpaSkyAtmosphere {
    /// Active sky preset (`1 = Earth`, `2 = Twilight`, `3 = Warm Sunset`).
    pub mode: u8,
}

/// Internal camera tag tracking the last applied [`PostProcessParams::sky_mode`] so
/// [`AtmosphereEnvironmentMapLight`] is only inserted when the sky preset actually changes.
#[cfg(feature = "bevy_pbr")]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KalpaAppliedSkyMode(pub u8);

/// Camera post-processing, atmospheric sky IBL, & distance fog parameters (`40 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Bloom`], [`Tonemapping`], [`DistanceFog`], and (when `sky_mode != 0`)
/// Bevy's physically-based [`Atmosphere`] + [`AtmosphereSettings`] + [`AtmosphereEnvironmentMapLight`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct PostProcessParams {
    /// Bloom scatter intensity in `0.0..=1.0` (default `0.15`).
    pub bloom_intensity: f32,
    /// Bloom luminance prefilter threshold (default `1.0`).
    pub bloom_threshold: f32,
    /// Linear RGBA distance fog color (default `[0.5, 0.5, 0.5, 1.0]`).
    pub fog_color: [f32; 4],
    /// Linear fog start distance in world units (default `10.0`).
    pub fog_start: f32,
    /// Linear fog full-opacity distance in world units (default `100.0`).
    pub fog_end: f32,
    /// Exponential / exponential-squared fog density (default `0.01`).
    pub fog_density: f32,
    /// Tonemapping curve (`0=None, 1=Linear, 2=Reinhard, 3=ReinhardLuminance, 4=AcesFitted, 5=AgX, 6=SomewhatBoringDisplayTransform, 7=TonyMcMapface, 8=BlenderFilmic, 9=KhronosPbrNeutral`).
    pub tonemapping: u8,
    /// Non-zero attaches and updates [`Bloom`] (`0` = disabled / removed).
    pub bloom_enabled: u8,
    /// Fog falloff mode (`0 = Off`, `1 = Linear`, `2 = Exponential`, `3 = ExponentialSquared`).
    pub fog_mode: u8,
    /// Procedural physical atmosphere + real-time sky IBL (`0 = Off`, `1 = Earth Daylight/Golden Hour`, `2 = Deep Twilight/Dusk`, `3 = Warm Sunset/Studio IBL`).
    pub sky_mode: u8,
}

impl Default for PostProcessParams {
    fn default() -> Self {
        Self {
            bloom_intensity: 0.15,
            bloom_threshold: 1.0,
            fog_color: [0.5, 0.5, 0.5, 1.0],
            fog_start: 10.0,
            fog_end: 100.0,
            fog_density: 0.01,
            tonemapping: 7, // TonyMcMapface (Bevy default)
            bloom_enabled: 0,
            fog_mode: 0,
            sky_mode: 0,
        }
    }
}

impl PostProcessParams {
    /// Maps the wire `tonemapping` discriminant to Bevy's [`Tonemapping`] enum.
    #[inline]
    pub(crate) fn tonemapping_bevy(&self) -> Tonemapping {
        match self.tonemapping {
            0 => Tonemapping::None,
            1 => Tonemapping::Linear,
            2 => Tonemapping::Reinhard,
            3 => Tonemapping::ReinhardLuminance,
            4 => Tonemapping::AcesFitted,
            5 => Tonemapping::AgX,
            6 => Tonemapping::SomewhatBoringDisplayTransform,
            8 => Tonemapping::BlenderFilmic,
            9 => Tonemapping::KhronosPbrNeutral,
            _ => Tonemapping::TonyMcMapface,
        }
    }

    /// Builds a [`Bloom`] component from `bloom_intensity` and `bloom_threshold`.
    #[inline]
    pub(crate) fn bloom_bevy(&self) -> Bloom {
        Bloom {
            intensity: self.bloom_intensity,
            prefilter: BloomPrefilter {
                threshold: self.bloom_threshold,
                ..Bloom::NATURAL.prefilter
            },
            ..Bloom::NATURAL
        }
    }

    /// Builds a [`DistanceFog`] component when `fog_mode != 0`, or `None` when disabled.
    #[cfg(feature = "bevy_pbr")]
    #[inline]
    pub(crate) fn fog_bevy(&self) -> Option<DistanceFog> {
        let falloff = match self.fog_mode {
            1 => FogFalloff::Linear {
                start: self.fog_start,
                end: self.fog_end,
            },
            2 => FogFalloff::Exponential {
                density: self.fog_density,
            },
            3 => FogFalloff::ExponentialSquared {
                density: self.fog_density,
            },
            _ => return None,
        };
        Some(DistanceFog {
            color: linear_rgba_color(self.fog_color),
            falloff,
            ..Default::default()
        })
    }
}

#[cfg(feature = "bevy_pbr")]
type PostProcessQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, PostProcessParams>,
        Option<&'static mut Bloom>,
        Option<&'static mut Tonemapping>,
        Option<&'static mut DistanceFog>,
        Has<AtmosphereSettings>,
        Option<&'static KalpaAppliedSkyMode>,
        Option<&'static mut Exposure>,
        Has<Camera3d>,
        Option<&'static Camera>,
    ),
>;

#[cfg(not(feature = "bevy_pbr"))]
type PostProcessQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, PostProcessParams>,
        Option<&'static mut Bloom>,
        Option<&'static mut Tonemapping>,
    ),
>;

/// Bundled `SystemParam` for camera post-processing, atmospheric sky IBL, and distance fog sync.
#[derive(SystemParam)]
pub(crate) struct PostProcessSyncParams<'w, 's> {
    query: PostProcessQuery<'w, 's>,
    #[cfg(feature = "bevy_pbr")]
    sky_entities: Query<'w, 's, (Entity, &'static mut KalpaSkyAtmosphere, &'static mut Atmosphere)>,
    #[cfg(feature = "bevy_pbr")]
    scattering_media: Option<ResMut<'w, Assets<ScatteringMedium>>>,
    #[cfg(feature = "bevy_pbr")]
    earth_medium: Local<'s, Option<Handle<ScatteringMedium>>>,
}

#[cfg(feature = "bevy_pbr")]
#[inline]
fn build_sky_atmosphere(mode: u8, earth_medium: Handle<ScatteringMedium>) -> Atmosphere {
    let mut atmo = Atmosphere::earth(earth_medium);
    match mode {
        2 => {
            // Deep twilight ocean/slate ground bounce so low-sun dusk reflections stay crisp and rich
            atmo.ground_albedo = Vec3::new(0.10, 0.16, 0.28);
        }
        3 => {
            // Warm terracotta/amber ground bounce for golden-hour & studio showcase lighting
            atmo.ground_albedo = Vec3::new(0.42, 0.30, 0.20);
        }
        _ => {}
    }
    atmo
}

#[cfg(feature = "bevy_pbr")]
#[inline]
fn sky_exposure_ev100(mode: u8) -> f32 {
    match mode {
        2 => 11.4,
        3 => 12.2,
        _ => 12.8,
    }
}

#[cfg(feature = "bevy_pbr")]
#[inline]
fn sky_ibl_intensity(mode: u8) -> f32 {
    match mode {
        2 => 1.5,
        3 => 1.3,
        _ => 1.05,
    }
}

impl PostProcessSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        #[cfg(feature = "bevy_pbr")]
        let mut active_sky_mode: u8 = 0;

        #[cfg(feature = "bevy_pbr")]
        {
            let has_scattering = self.scattering_media.is_some();
            let sky_ready = has_scattering && !self.sky_entities.is_empty();

            for (
                entity,
                pp,
                mut bloom_opt,
                mut tm_opt,
                mut fog_opt,
                has_atmo,
                applied_sky,
                mut exp_opt,
                has_cam3d,
                cam_opt,
            ) in &mut self.query
            {
                let cam_active = has_cam3d && cam_opt.is_some_and(|c| c.is_active);
                if pp.sky_mode != 0 && cam_active && active_sky_mode == 0 {
                    active_sky_mode = pp.sky_mode;
                }

                if pp.is_changed() {
                    if pp.bloom_enabled != 0 {
                        let target = pp.bloom_bevy();
                        if let Some(ref mut bloom) = bloom_opt {
                            **bloom = target;
                        } else {
                            commands.entity(entity).insert(target);
                        }
                    } else if bloom_opt.is_some() {
                        commands.entity(entity).try_remove::<Bloom>();
                    }

                    let target_tm = pp.tonemapping_bevy();
                    if let Some(ref mut tm) = tm_opt {
                        if **tm != target_tm {
                            **tm = target_tm;
                        }
                    } else {
                        commands.entity(entity).insert(target_tm);
                    }

                    if let Some(target_fog) = pp.fog_bevy() {
                        if let Some(ref mut fog) = fog_opt {
                            **fog = target_fog;
                        } else {
                            commands.entity(entity).insert(target_fog);
                        }
                    } else if fog_opt.is_some() {
                        commands.entity(entity).try_remove::<DistanceFog>();
                    }
                }

                // Wait until `Camera3d` is active with a computed render target AND the
                // managed `Atmosphere` world entity exists so `prepare_atmosphere_transforms`
                // always populates the uniform buffer before `AtmosphereEnvironmentMapLight`
                // creates its probe bind group.
                let cam_ready =
                    cam_active && cam_opt.is_some_and(|c| c.physical_target_size().is_some());
                let wants_sky = sky_ready && cam_ready && pp.sky_mode != 0;

                if wants_sky {
                    let mode_changed = applied_sky.is_none_or(|m| m.0 != pp.sky_mode);
                    if !has_atmo || mode_changed {
                        let ev = sky_exposure_ev100(pp.sky_mode);
                        let ibl = AtmosphereEnvironmentMapLight {
                            intensity: sky_ibl_intensity(pp.sky_mode),
                            ..Default::default()
                        };
                        commands.entity(entity).insert((
                            AtmosphereSettings::default(),
                            ibl,
                            KalpaAppliedSkyMode(pp.sky_mode),
                        ));
                        if let Some(ref mut exp) = exp_opt {
                            if (exp.ev100 - ev).abs() > f32::EPSILON {
                                exp.ev100 = ev;
                            }
                        } else {
                            commands.entity(entity).insert(Exposure { ev100: ev });
                        }
                    }
                } else if has_atmo || applied_sky.is_some() {
                    commands.entity(entity).try_remove::<(
                        AtmosphereSettings,
                        AtmosphereEnvironmentMapLight,
                        KalpaAppliedSkyMode,
                    )>();
                    if let Some(ref mut exp) = exp_opt {
                        let default_exp = Exposure::default();
                        if (exp.ev100 - default_exp.ev100).abs() > f32::EPSILON {
                            **exp = default_exp;
                        }
                    }
                }
            }

            if let Some(ref mut media) = self.scattering_media {
                if active_sky_mode != 0 {
                    let medium_handle = self
                        .earth_medium
                        .get_or_insert_with(|| media.add(ScatteringMedium::earth(256, 256)))
                        .clone();
                    if let Some((_, mut sky_tag, mut atmo)) = self.sky_entities.iter_mut().next() {
                        if sky_tag.mode != active_sky_mode {
                            sky_tag.mode = active_sky_mode;
                            *atmo = build_sky_atmosphere(active_sky_mode, medium_handle);
                        }
                    } else {
                        let atmo = build_sky_atmosphere(active_sky_mode, medium_handle);
                        let inner_r = atmo.inner_radius;
                        let pos = Vec3::new(0.0, -inner_r, 0.0);
                        commands.spawn((
                            KalpaSkyAtmosphere {
                                mode: active_sky_mode,
                            },
                            atmo,
                            Transform::from_translation(pos),
                            GlobalTransform::from_translation(pos),
                        ));
                    }
                } else {
                    for (sky_ent, _, _) in self.sky_entities.iter() {
                        commands.entity(sky_ent).despawn();
                    }
                }
            }
        }

        #[cfg(not(feature = "bevy_pbr"))]
        {
            let Ok(iter) = self.query.contiguous_iter_mut() else {
                return;
            };
            for (entities, pp_ref, mut bloom_opt, mut tm_opt) in iter {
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
                    sync_bloom_and_tonemapping(
                        commands,
                        entities[i],
                        &pps[i],
                        &mut bloom_opt,
                        &mut tm_opt,
                        i,
                    );
                }
            }
        }
    }
}

#[cfg(not(feature = "bevy_pbr"))]
use bevy_ecs::change_detection::ContiguousMut;

#[cfg(not(feature = "bevy_pbr"))]
#[inline]
fn sync_bloom_and_tonemapping(
    commands: &mut Commands,
    entity: Entity,
    pp: &PostProcessParams,
    bloom_opt: &mut Option<ContiguousMut<'_, Bloom>>,
    tm_opt: &mut Option<ContiguousMut<'_, Tonemapping>>,
    idx: usize,
) {
    if pp.bloom_enabled != 0 {
        let target = pp.bloom_bevy();
        if let Some(blooms) = bloom_opt {
            mutate_contiguous_at(blooms, idx, |b| *b = target);
        } else {
            commands.entity(entity).insert(target);
        }
    } else if bloom_opt.is_some() {
        commands.entity(entity).try_remove::<Bloom>();
    }

    let target_tm = pp.tonemapping_bevy();
    if let Some(tms) = tm_opt {
        mutate_contiguous_at(tms, idx, |tm| *tm = target_tm);
    } else {
        commands.entity(entity).insert(target_tm);
    }
}

const _: () = {
    assert!(core::mem::size_of::<PostProcessParams>() == 40);
    assert!(core::mem::align_of::<PostProcessParams>() == 4);
};
