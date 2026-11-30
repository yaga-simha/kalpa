//! 2D sprite & texture atlas synchronization (`bevy_sprite`).
#![forbid(unsafe_code)]

use bevy_asset::{AssetServer, Assets, Handle};
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_image::{Image, TextureAtlas, TextureAtlasLayout};
use bevy_math::{Rect, UVec2, Vec2};
use bevy_sprite::{Sprite, SpriteAlphaMode};
use kalpa_abi::InlineStr;

use crate::cache::WeakAssetCache;
use crate::linear_rgba_color;
use crate::sync_util::{DeferredInserts, load_opt_asset, mutate_contiguous_at, table_has_changes};

/// HOT per-frame 2D sprite parameters (`48 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Sprite`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct SpriteParams {
    /// Linear RGBA tint color (default `[1.0, 1.0, 1.0, 1.0]`).
    pub color: [f32; 4],
    /// Optional custom world size `[width, height]` (values `<= 0.0` disable override).
    pub custom_size: [f32; 2],
    /// Optional source sub-rect `[min_x, min_y, max_x, max_y]` (disabled when `max <= min`).
    pub rect: [f32; 4],
    /// Active texture atlas frame index when paired with an atlas-enabled [`SpriteAssets`].
    pub atlas_index: u32,
    /// Non-zero flips horizontally along X.
    pub flip_x: u8,
    /// Non-zero flips vertically along Y.
    pub flip_y: u8,
    /// Sprite alpha mode (`0 = Opaque`, `1 = Mask(0.5)`, `2 = Blend`).
    pub alpha_mode: u8,
    /// Explicit zero padding (`48 B`).
    pub _pad: u8,
}

impl Default for SpriteParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            custom_size: [0.0, 0.0],
            rect: [0.0, 0.0, 0.0, 0.0],
            atlas_index: 0,
            flip_x: 0,
            flip_y: 0,
            alpha_mode: 2, // Blend (Bevy Sprite default)
            _pad: 0,
        }
    }
}

impl SpriteParams {
    #[inline]
    pub(crate) fn alpha_mode_bevy(&self) -> SpriteAlphaMode {
        match self.alpha_mode {
            0 => SpriteAlphaMode::Opaque,
            1 => SpriteAlphaMode::Mask(0.5),
            _ => SpriteAlphaMode::Blend,
        }
    }

    #[inline]
    pub(crate) fn custom_size_bevy(&self) -> Option<Vec2> {
        if self.custom_size[0] > 0.0 && self.custom_size[1] > 0.0 {
            Some(Vec2::from_array(self.custom_size))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn rect_bevy(&self) -> Option<Rect> {
        if self.rect[2] > self.rect[0] && self.rect[3] > self.rect[1] {
            Some(Rect::new(
                self.rect[0],
                self.rect[1],
                self.rect[2],
                self.rect[3],
            ))
        } else {
            None
        }
    }
}

/// COLD 2D sprite texture path & grid atlas layout descriptor (`144 B`, align `4`, zero padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct SpriteAssets {
    /// Image asset path.
    pub path: InlineStr<128>,
    /// Number of columns in the sprite sheet grid (`0` = no atlas).
    pub atlas_cols: u16,
    /// Number of rows in the sprite sheet grid (`0` = no atlas).
    pub atlas_rows: u16,
    /// Tile pixel dimensions `[width, height]` when atlas grid is active.
    pub tile_size: [u32; 2],
}

/// Deduplication key for cached [`TextureAtlasLayout`] handles.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AtlasLayoutKey {
    /// Tile pixel dimensions `[width, height]`.
    pub tile_size: [u32; 2],
    /// Grid column count.
    pub cols: u16,
    /// Grid row count.
    pub rows: u16,
}

/// Maximum number of tiles (`cols * rows`) allowed in a procedural sprite atlas grid.
pub const MAX_ATLAS_TILES: u32 = 65_536;

impl AtlasLayoutKey {
    /// Extracts a grid key when `cols > 0`, `rows > 0`, `tile_size` is non-zero,
    /// `cols * rows <= MAX_ATLAS_TILES`, and `tile_size * [cols, rows]` does not overflow `u32`.
    #[inline]
    pub fn from_sprite_assets(assets: &SpriteAssets) -> Option<Self> {
        if assets.atlas_cols == 0
            || assets.atlas_rows == 0
            || assets.tile_size[0] == 0
            || assets.tile_size[1] == 0
        {
            return None;
        }
        let cols = u32::from(assets.atlas_cols);
        let rows = u32::from(assets.atlas_rows);
        if cols.checked_mul(rows)? > MAX_ATLAS_TILES {
            return None;
        }
        assets.tile_size[0].checked_mul(cols)?;
        assets.tile_size[1].checked_mul(rows)?;
        Some(Self {
            tile_size: assets.tile_size,
            cols: assets.atlas_cols,
            rows: assets.atlas_rows,
        })
    }
}

/// Weak-reference deduplication cache for procedural grid [`TextureAtlasLayout`] assets.
#[derive(Resource, Default, Debug)]
pub struct AtlasLayoutCache {
    inner: WeakAssetCache<AtlasLayoutKey, TextureAtlasLayout>,
}

impl AtlasLayoutCache {
    /// Returns a live cached [`TextureAtlasLayout`] handle matching `key`, or allocates and caches one.
    pub fn get_or_insert(
        &mut self,
        key: AtlasLayoutKey,
        assets: &mut Assets<TextureAtlasLayout>,
        build: impl FnOnce() -> TextureAtlasLayout,
    ) -> Handle<TextureAtlasLayout> {
        self.inner.get_or_insert_by_ref(&key, assets, || key, build)
    }

    /// Prunes dropped layouts; returns count removed.
    pub fn prune_stale(&mut self, assets: &Assets<TextureAtlasLayout>) -> usize {
        self.inner.prune_stale(assets)
    }

    /// Number of keys currently tracked by the cache.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when the cache holds no keys.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

fn apply_sprite_fields(
    sprite: &mut Sprite,
    params: &SpriteParams,
    assets_comp: Option<&SpriteAssets>,
    reload_assets: bool,
    server: Option<&AssetServer>,
    atlas_cache: &mut AtlasLayoutCache,
    atlas_layouts: Option<&mut Assets<TextureAtlasLayout>>,
) {
    sprite.color = linear_rgba_color(params.color);
    sprite.flip_x = params.flip_x != 0;
    sprite.flip_y = params.flip_y != 0;
    sprite.custom_size = params.custom_size_bevy();
    sprite.rect = params.rect_bevy();
    sprite.alpha_mode = params.alpha_mode_bevy();

    if reload_assets {
        if let Some(a) = assets_comp {
            if let Some(img) = load_opt_asset::<Image>(server, &a.path) {
                sprite.image = img;
            } else if a.path.as_str().is_empty() {
                sprite.image = Handle::default();
            }
            if let (Some(key), Some(layouts)) =
                (AtlasLayoutKey::from_sprite_assets(a), atlas_layouts)
            {
                let layout = atlas_cache.get_or_insert(key, layouts, || {
                    TextureAtlasLayout::from_grid(
                        UVec2::new(key.tile_size[0], key.tile_size[1]),
                        key.cols as u32,
                        key.rows as u32,
                        None,
                        None,
                    )
                });
                sprite.texture_atlas = Some(TextureAtlas {
                    layout,
                    index: params.atlas_index as usize,
                });
            } else {
                sprite.texture_atlas = None;
            }
        } else {
            sprite.texture_atlas = None;
        }
    } else if let Some(atlas) = sprite.texture_atlas.as_mut() {
        atlas.index = params.atlas_index as usize;
    }
}

type SpriteSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Option<Ref<'static, SpriteParams>>,
        Option<Ref<'static, SpriteAssets>>,
        Option<&'static mut Sprite>,
    ),
    Or<(With<SpriteParams>, With<SpriteAssets>)>,
>;

/// Bundled `SystemParam` for 2D sprite synchronization.
#[derive(SystemParam)]
pub(crate) struct SpriteSyncParams<'w, 's> {
    atlas_cache: ResMut<'w, AtlasLayoutCache>,
    atlas_layouts: Option<ResMut<'w, Assets<TextureAtlasLayout>>>,
    query: SpriteSyncQuery<'w, 's>,
}

impl SpriteSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands, server: Option<&AssetServer>) {
        let Ok(iter) = self.query.contiguous_iter_mut() else {
            return;
        };
        let default_params = SpriteParams::default();
        let mut new_sprites = DeferredInserts::<Sprite>::default();

        for (entities, params_opt, assets_opt, mut existing_opt) in iter {
            let p_parts = params_opt.map(ContiguousRef::split);
            let a_parts = assets_opt.map(ContiguousRef::split);
            let p_changed = p_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
            let a_changed = a_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
            if !p_changed && !a_changed {
                continue;
            }
            let len = entities.len();
            if existing_opt.is_none() {
                new_sprites.set_capacity_hint(len);
            }
            for i in 0..len {
                let pc = p_changed
                    && p_parts.as_ref().is_some_and(|(_, t)| {
                        t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                    });
                let ac = a_changed
                    && a_parts.as_ref().is_some_and(|(_, t)| {
                        t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                    });
                if !pc && !ac {
                    continue;
                }
                let params = p_parts.as_ref().map_or(&default_params, |(p, _)| &p[i]);
                let assets_val = a_parts.as_ref().map(|(a, _)| &a[i]);

                if let Some(ref mut sprites) = existing_opt {
                    mutate_contiguous_at(sprites, i, |sprite| {
                        apply_sprite_fields(
                            sprite,
                            params,
                            assets_val,
                            ac,
                            server,
                            &mut self.atlas_cache,
                            self.atlas_layouts.as_deref_mut(),
                        );
                    });
                } else {
                    let mut sprite = Sprite::default();
                    apply_sprite_fields(
                        &mut sprite,
                        params,
                        assets_val,
                        true,
                        server,
                        &mut self.atlas_cache,
                        self.atlas_layouts.as_deref_mut(),
                    );
                    new_sprites.push(entities[i], sprite);
                }
            }
        }

        new_sprites.flush(commands);
    }
}

const _: () = {
    assert!(core::mem::size_of::<SpriteParams>() == 48);
    assert!(core::mem::align_of::<SpriteParams>() == 4);
    assert!(core::mem::size_of::<SpriteAssets>() == 144);
    assert!(core::mem::align_of::<SpriteAssets>() == 4);
};
