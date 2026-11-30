//! Post-processing & atmospheric fog synchronization (`bevy_post_process`).
#![forbid(unsafe_code)]

use bevy_core_pipeline::tonemapping::Tonemapping;
use bevy_ecs::prelude::*;
#[cfg(feature = "bevy_pbr")]
use bevy_pbr::{DistanceFog, FogFalloff};
use bevy_post_process::bloom::{Bloom, BloomPrefilter};

#[cfg(feature = "bevy_pbr")]
use crate::linear_rgba_color;

/// Camera post-processing & distance fog parameters (`40 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Bloom`], [`Tonemapping`], and [`DistanceFog`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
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
    /// Explicit zero padding (`40 B`).
    pub _pad: u8,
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
            _pad: 0,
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
        &'static PostProcessParams,
        Option<&'static mut Bloom>,
        Option<&'static mut Tonemapping>,
        Option<&'static mut DistanceFog>,
    ),
    Changed<PostProcessParams>,
>;

#[cfg(not(feature = "bevy_pbr"))]
type PostProcessQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static PostProcessParams,
        Option<&'static mut Bloom>,
        Option<&'static mut Tonemapping>,
    ),
    Changed<PostProcessParams>,
>;

/// Synchronizes changed [`PostProcessParams`] into [`Bloom`], [`Tonemapping`], and (when
/// `bevy_pbr` is enabled) [`DistanceFog`].
pub(crate) fn sync_post_process(mut commands: Commands, mut query: PostProcessQuery) {
    if query.is_empty() {
        return;
    }
    #[cfg(feature = "bevy_pbr")]
    for (entity, pp, bloom, tonemapping, fog) in &mut query {
        sync_bloom_and_tonemapping(&mut commands, entity, pp, bloom, tonemapping);

        if let Some(target_fog) = pp.fog_bevy() {
            if let Some(mut f) = fog {
                *f = target_fog;
            } else {
                commands.entity(entity).insert(target_fog);
            }
        } else if fog.is_some() {
            commands.entity(entity).try_remove::<DistanceFog>();
        }
    }
    #[cfg(not(feature = "bevy_pbr"))]
    for (entity, pp, bloom, tonemapping) in &mut query {
        sync_bloom_and_tonemapping(&mut commands, entity, pp, bloom, tonemapping);
    }
}

fn sync_bloom_and_tonemapping(
    commands: &mut Commands,
    entity: Entity,
    pp: &PostProcessParams,
    bloom: Option<Mut<'_, Bloom>>,
    tonemapping: Option<Mut<'_, Tonemapping>>,
) {
    if pp.bloom_enabled != 0 {
        let target = pp.bloom_bevy();
        if let Some(mut b) = bloom {
            *b = target;
        } else {
            commands.entity(entity).insert(target);
        }
    } else if bloom.is_some() {
        commands.entity(entity).try_remove::<Bloom>();
    }

    let target_tm = pp.tonemapping_bevy();
    if let Some(mut tm) = tonemapping {
        *tm = target_tm;
    } else {
        commands.entity(entity).insert(target_tm);
    }
}

const _: () = {
    assert!(core::mem::size_of::<PostProcessParams>() == 40);
    assert!(core::mem::align_of::<PostProcessParams>() == 4);
};
