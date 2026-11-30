//! 2D/world-space text synchronization (`bevy_text`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_camera::Camera;
use bevy_ecs::prelude::*;
use bevy_math::Quat;
use bevy_sprite::Text2d;
use bevy_text::{Font, FontSize, FontSource, TextColor, TextFont};
use bevy_transform::components::{GlobalTransform, Transform};
use kalpa_abi::InlineStr;

use crate::linear_rgba_color;
use crate::sync_util::load_opt_asset;

/// World-space / 2D text content and style (`88 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Text2d`], [`TextFont`], and [`TextColor`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct WorldText {
    /// Inline UTF-8 text string (up to 60 bytes).
    pub text: InlineStr<60>,
    /// Linear RGBA text color (default `[1.0, 1.0, 1.0, 1.0]`).
    pub color: [f32; 4],
    /// Font size in logical pixels (`FontSize::Px`, default `24.0`).
    pub font_size: f32,
    /// Non-zero rotates the entity's [`Transform`] to face the active [`Camera`].
    pub billboard: u8,
    /// Explicit zero padding (`88 B`).
    pub _pad: [u8; 3],
}

impl Default for WorldText {
    fn default() -> Self {
        Self {
            text: InlineStr::default(),
            color: [1.0, 1.0, 1.0, 1.0],
            font_size: 24.0,
            billboard: 0,
            _pad: [0; 3],
        }
    }
}

/// Optional font asset path paired with [`WorldText`] (`132 B`, align `4`, zero implicit padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FontAsset {
    /// Asset path to `.ttf` / `.otf` font file (empty = Bevy default font).
    pub path: InlineStr<128>,
}

type WorldTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static WorldText,
        Option<Ref<'static, FontAsset>>,
        Option<&'static mut Text2d>,
        Option<&'static mut TextFont>,
        Option<&'static mut TextColor>,
    ),
    Or<(Changed<WorldText>, Changed<FontAsset>)>,
>;

/// Synchronizes changed [`WorldText`] and [`FontAsset`] into [`Text2d`], [`TextFont`], and [`TextColor`].
pub(crate) fn sync_world_text(
    mut commands: Commands,
    asset_server: Option<Res<AssetServer>>,
    mut query: WorldTextQuery,
) {
    if query.is_empty() {
        return;
    }
    let server = asset_server.as_deref();

    for (entity, wt, font_ref, text2d_opt, font_opt, color_opt) in &mut query {
        let text_str = wt.text.as_str();
        if let Some(mut t2d) = text2d_opt {
            if t2d.0 != text_str {
                t2d.0 = text_str.to_owned();
            }
        } else {
            commands.entity(entity).insert(Text2d::new(text_str));
        }

        let target_color = linear_rgba_color(wt.color);
        if let Some(mut tc) = color_opt {
            tc.0 = target_color;
        } else {
            commands.entity(entity).insert(TextColor(target_color));
        }

        let reload_font = font_opt.is_none() || font_ref.as_ref().is_some_and(Ref::is_changed);
        if let Some(mut tf) = font_opt {
            tf.font_size = FontSize::Px(wt.font_size);
            if reload_font {
                tf.font = font_ref
                    .as_deref()
                    .and_then(|fa| load_opt_asset::<Font>(server, &fa.path))
                    .map(FontSource::Handle)
                    .unwrap_or_default();
            }
        } else {
            let font_source = font_ref
                .as_deref()
                .and_then(|fa| load_opt_asset::<Font>(server, &fa.path))
                .map(FontSource::Handle)
                .unwrap_or_default();
            commands.entity(entity).insert(TextFont {
                font: font_source,
                font_size: FontSize::Px(wt.font_size),
                ..Default::default()
            });
        }
    }
}

/// Extracts a finite world-space rotation from a [`GlobalTransform`], falling back to
/// [`Quat::IDENTITY`] when the linear 3x3 matrix is singular, near-zero, or non-finite.
#[inline]
fn safe_global_rotation(gt: &GlobalTransform) -> Quat {
    let m = gt.affine().matrix3;
    let det = m.determinant();
    let axes_ok = m.x_axis.is_finite()
        && m.y_axis.is_finite()
        && m.z_axis.is_finite()
        && m.x_axis.length_squared() > 1e-12
        && m.y_axis.length_squared() > 1e-12
        && m.z_axis.length_squared() > 1e-12;
    if det.is_finite() && det.abs() > 1e-12 && axes_ok {
        let rot = gt.to_scale_rotation_translation().1;
        if rot.is_finite() {
            return rot;
        }
    }
    Quat::IDENTITY
}

/// Orients [`WorldText`] entities with `billboard != 0` toward the active [`Camera`].
pub(crate) fn sync_text_billboards(
    cameras: Query<(&Camera, &GlobalTransform)>,
    mut texts: Query<(&WorldText, &mut Transform), Without<Camera>>,
) {
    let Some((_, cam_xform)) = cameras.iter().find(|(cam, _)| cam.is_active) else {
        return;
    };
    let cam_rot = safe_global_rotation(cam_xform);
    for (wt, mut xform) in &mut texts {
        if wt.billboard != 0 && xform.rotation != cam_rot {
            xform.rotation = cam_rot;
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<WorldText>() == 88);
    assert!(core::mem::align_of::<WorldText>() == 4);
    assert!(core::mem::size_of::<FontAsset>() == 132);
    assert!(core::mem::align_of::<FontAsset>() == 4);
};
