//! 2D/world-space text synchronization (`bevy_text`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_camera::Camera;
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_math::Quat;
use bevy_sprite::Text2d;
use bevy_text::{Font, FontSize, FontSource, TextColor, TextFont};
use bevy_transform::components::{GlobalTransform, Transform};
use kalpa_abi::InlineStr;

use crate::linear_rgba_color;
use crate::sync_util::{DeferredInserts, load_opt_asset, mutate_contiguous_at, table_has_changes};

/// World-space / 2D text content and style (`88 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Text2d`], [`TextFont`], and [`TextColor`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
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
#[component(summary_tick)]
pub struct FontAsset {
    /// Asset path to `.ttf` / `.otf` font file (empty = Bevy default font).
    pub path: InlineStr<128>,
}

type WorldTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, WorldText>,
        Option<Ref<'static, FontAsset>>,
        Option<&'static mut Text2d>,
        Option<&'static mut TextFont>,
        Option<&'static mut TextColor>,
    ),
>;

/// Bundled `SystemParam` for world-space text synchronization.
#[derive(SystemParam)]
pub(crate) struct TextSyncParams<'w, 's> {
    query: WorldTextQuery<'w, 's>,
}

impl TextSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands, server: Option<&AssetServer>) {
        let Ok(iter) = self.query.contiguous_iter_mut() else {
            return;
        };
        let mut new_full = DeferredInserts::<(Text2d, TextFont, TextColor)>::default();

        for (entities, wt_ref, font_opt, mut text2d_opt, mut tfont_opt, mut tcolor_opt) in iter {
            let (wts, wt_ticks) = ContiguousRef::split(wt_ref);
            let fa_parts = font_opt.map(ContiguousRef::split);
            let wt_changed = table_has_changes(&wt_ticks);
            let fa_changed = fa_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
            if !wt_changed && !fa_changed {
                continue;
            }
            let wt_c = wt_ticks.changed();
            let wt_last = wt_ticks.last_run();
            let wt_this = wt_ticks.this_run();
            let len = wts.len();
            let all_missing = text2d_opt.is_none() && tfont_opt.is_none() && tcolor_opt.is_none();
            if all_missing {
                new_full.set_capacity_hint(len);
            }

            for i in 0..len {
                let wc = wt_changed && wt_c[i].is_newer_than(wt_last, wt_this);
                let fc = fa_changed
                    && fa_parts.as_ref().is_some_and(|(_, t)| {
                        t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                    });
                if !wc && !fc {
                    continue;
                }
                let entity = entities[i];
                let wt = &wts[i];
                let text_str = wt.text.as_str();
                let target_color = linear_rgba_color(wt.color);
                let font_asset = fa_parts.as_ref().map(|(fa, _)| &fa[i]);

                if all_missing {
                    let font_source = font_asset
                        .and_then(|fa| load_opt_asset::<Font>(server, &fa.path))
                        .map(FontSource::Handle)
                        .unwrap_or_default();
                    new_full.push(
                        entity,
                        (
                            Text2d::new(text_str),
                            TextFont {
                                font: font_source,
                                font_size: FontSize::Px(wt.font_size),
                                ..Default::default()
                            },
                            TextColor(target_color),
                        ),
                    );
                    continue;
                }

                if let Some(ref mut t2ds) = text2d_opt {
                    if t2ds[i].0 != text_str {
                        mutate_contiguous_at(t2ds, i, |t2d| {
                            t2d.0.clear();
                            t2d.0.push_str(text_str);
                        });
                    }
                } else {
                    commands.entity(entity).insert(Text2d::new(text_str));
                }

                if let Some(ref mut tcs) = tcolor_opt {
                    mutate_contiguous_at(tcs, i, |tc| tc.0 = target_color);
                } else {
                    commands.entity(entity).insert(TextColor(target_color));
                }

                if let Some(ref mut tfs) = tfont_opt {
                    mutate_contiguous_at(tfs, i, |tf| {
                        tf.font_size = FontSize::Px(wt.font_size);
                        if fc {
                            tf.font = font_asset
                                .and_then(|fa| load_opt_asset::<Font>(server, &fa.path))
                                .map(FontSource::Handle)
                                .unwrap_or_default();
                        }
                    });
                } else {
                    let font_source = font_asset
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

        new_full.flush(commands);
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

/// Run condition returning `true` only when at least one [`WorldText`] entity exists.
#[inline]
pub(crate) fn has_world_texts(texts: Query<(), With<WorldText>>) -> bool {
    !texts.is_empty()
}

/// Orients [`WorldText`] entities with `billboard != 0` toward the active [`Camera`].
pub(crate) fn sync_text_billboards(
    cameras: Query<(&Camera, &GlobalTransform)>,
    mut texts: Query<(&WorldText, &mut Transform), Without<Camera>>,
) {
    if texts.is_empty() {
        return;
    }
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
