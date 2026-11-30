//! Feathers theme resource (`UiTheme`), `FeathersTheme` preset selector, `@sparse UiThemeToken`
//! per-entity overrides, `feathers_theme::*` leaves, and Bevy `#26488` `ThemedText` propagation fix.
#![forbid(unsafe_code)]

use bevy_app::Propagate;
use bevy_color::Color;
use bevy_ecs::hierarchy::Children;
use bevy_ecs::prelude::*;
use bevy_feathers::dark_theme::create_dark_theme;
use bevy_feathers::theme::{
    InheritableThemeTextColor, SurfaceLevel, ThemeBackgroundColor, ThemeBorderColor, ThemeContext,
    ThemeTextColor, ThemeToken, ThemedText,
};
pub use bevy_feathers::theme::UiTheme;
use bevy_feathers::tokens;
use bevy_text::TextColor;
use bevy_ui::{BackgroundColor, BorderColor};
use kalpa_abi::InlineStr;

use crate::feathers::containers::decode_surface_level;
use crate::linear_rgba_color;

/// Singleton POD theme preset resource (`4 B`, align `4`) synchronized with Bevy [`UiTheme`].
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FeathersTheme {
    /// Theme preset (`0 = Dark` (default), `1 = Light`).
    pub preset: u8,
    /// Explicit trailing alignment padding (`4 B`).
    pub _pad: [u8; 3],
}

/// `@sparse` entity-local theme token override (`72 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(storage = "SparseSet")]
pub struct UiThemeToken {
    /// Feathers design token name (e.g. `"feathers.pane.body.bg"`).
    pub token_name: InlineStr<48>,
    /// Linear RGBA override color.
    pub color: [f32; 4],
    /// Non-zero activates this token override.
    pub override_active: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiThemeToken {
    fn default() -> Self {
        Self {
            token_name: InlineStr::default(),
            color: [0.0; 4],
            override_active: 1,
            _pad: [0; 3],
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<FeathersTheme>() == 4);
    assert!(core::mem::align_of::<FeathersTheme>() == 1);
    assert!(core::mem::size_of::<UiThemeToken>() == 72);
    assert!(core::mem::align_of::<UiThemeToken>() == 4);
};

/// Builds Bevy Feathers' light preset while preserving the complete dark-theme token mapping so
/// every standard semantic lookup resolves cleanly with zero missing-token warnings.
pub(crate) fn create_light_theme() -> bevy_feathers::theme::ThemeProps {
    let mut props = create_dark_theme();
    let base = props.semantic_base.clone();
    let remap = |tok: &ThemeToken, props: &mut bevy_feathers::theme::ThemeProps, color: Color| {
        if let Some(sem) = props.token_assignments.get(tok).cloned() {
            props.semantic_base.insert(sem, color);
        }
    };
    let _ = base;
    remap(&tokens::WINDOW_BG, &mut props, Color::srgb(0.94, 0.94, 0.96));
    remap(&tokens::PANE_HEADER_BG, &mut props, Color::srgb(0.88, 0.89, 0.92));
    remap(&tokens::PANE_BODY_BG, &mut props, Color::srgb(0.96, 0.96, 0.98));
    remap(&tokens::SUBPANE_HEADER_BG, &mut props, Color::srgb(0.86, 0.87, 0.90));
    remap(&tokens::SUBPANE_BODY_BG, &mut props, Color::srgb(0.92, 0.93, 0.95));
    remap(&tokens::GROUP_BG, &mut props, Color::srgb(0.91, 0.92, 0.95));
    remap(&tokens::DIALOG_BG, &mut props, Color::srgb(0.96, 0.96, 0.98));
    remap(&tokens::MENU_BG, &mut props, Color::srgb(0.97, 0.97, 0.99));
    remap(&tokens::TEXT_MAIN, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::TEXT_DIM, &mut props, Color::srgb(0.38, 0.40, 0.46));
    remap(&tokens::PANE_HEADER_TEXT, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::BUTTON_TEXT, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::BUTTON_BG, &mut props, Color::srgb(0.84, 0.85, 0.89));
    remap(&tokens::CHECKBOX_TEXT, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::RADIO_TEXT, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::TEXT_INPUT_BG, &mut props, Color::srgb(1.0, 1.0, 1.0));
    remap(&tokens::TEXT_INPUT_TEXT, &mut props, Color::srgb(0.08, 0.09, 0.12));
    remap(&tokens::DIALOG_TEXT, &mut props, Color::srgb(0.10, 0.11, 0.14));
    remap(&tokens::DIALOG_HEADER_TEXT, &mut props, Color::srgb(0.08, 0.09, 0.12));
    props.semantic_overrides.clear();
    props
}

/// Applies a token override onto `theme`, inserting a direct semantic assignment if the token was
/// previously unknown.
pub(crate) fn apply_token_override(theme: &mut UiTheme, token: &str, color: [f32; 4]) {
    if token.is_empty() {
        return;
    }
    let tok = ThemeToken::new(smol_str::SmolStr::new(token));
    let rgba = linear_rgba_color(color);
    let sem = if let Some(existing) = theme.0.token_assignments.get(&tok) {
        existing.clone()
    } else {
        let created = bevy_feathers::theme::SemanticToken::new(smol_str::SmolStr::new(token));
        theme.0.token_assignments.insert(tok, created.clone());
        created
    };
    theme.0.semantic_base.insert(sem.clone(), rgba);
    for overrides in theme.0.semantic_overrides.values_mut() {
        overrides.remove(&sem);
    }
}

/// Safe Rust functions mirroring `extern fn feathers_theme::*` for graduated `transpile_rust`.
#[allow(missing_docs)]
pub mod feathers_theme {
    use bevy_math::Vec4;
    use kalpa_abi::InlineStr;

    use super::{UiTheme, apply_token_override, create_dark_theme, create_light_theme};

    #[inline]
    pub fn set_token(theme: &mut UiTheme, token: InlineStr<48>, color: Vec4) {
        apply_token_override(theme, token.as_str(), color.to_array());
    }

    #[inline]
    pub fn reset_token(theme: &mut UiTheme, token: InlineStr<48>) {
        let defaults = create_dark_theme();
        let tok = bevy_feathers::theme::ThemeToken::new(smol_str::SmolStr::new(token.as_str()));
        if let Some(sem) = defaults.token_assignments.get(&tok)
            && let Some(&color) = defaults.semantic_base.get(sem)
        {
            theme.0.semantic_base.insert(sem.clone(), color);
        }
    }

    #[inline]
    pub fn set_preset(theme: &mut UiTheme, preset: u8) {
        theme.0 = if preset == 1 {
            create_light_theme()
        } else {
            create_dark_theme()
        };
    }
}

/// C-ABI direct-linked JIT leaf: `feathers_theme::set_token(&mut UiTheme, InlineStr<48>, vec4)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_feathers_theme_set_token(
    theme: &mut UiTheme,
    token: &InlineStr<48>,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) {
    apply_token_override(theme, token.as_str(), [r, g, b, a]);
}

/// C-ABI direct-linked JIT leaf: `feathers_theme::reset_token(&mut UiTheme, InlineStr<48>)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_feathers_theme_reset_token(theme: &mut UiTheme, token: &InlineStr<48>) {
    feathers_theme::reset_token(theme, *token);
}

/// Syncs [`FeathersTheme::preset`] switches into [`UiTheme`] and applies `@sparse` [`UiThemeToken`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_feathers_theme(
    preset_cfg: Res<FeathersTheme>,
    mut theme: ResMut<UiTheme>,
    mut last_preset: Local<Option<u8>>,
    token_q: Query<(&UiThemeToken, Option<&ThemeContext>), Changed<UiThemeToken>>,
) {
    if preset_cfg.is_changed() && *last_preset != Some(preset_cfg.preset) {
        *last_preset = Some(preset_cfg.preset);
        theme.0 = if preset_cfg.preset == 1 {
            create_light_theme()
        } else {
            create_dark_theme()
        };
    }
    for (tok, ctx_opt) in &token_q {
        if tok.override_active == 0 || tok.token_name.as_str().is_empty() {
            continue;
        }
        let design = ThemeToken::new(smol_str::SmolStr::new(tok.token_name.as_str()));
        let rgba = linear_rgba_color(tok.color);
        if let Some(ctx) = ctx_opt {
            let sem = theme
                .0
                .token_assignments
                .get(&design)
                .cloned()
                .unwrap_or_else(|| {
                    let s = bevy_feathers::theme::SemanticToken::new(smol_str::SmolStr::new(
                        tok.token_name.as_str(),
                    ));
                    theme.0.token_assignments.insert(design, s.clone());
                    s
                });
            theme
                .0
                .semantic_overrides
                .entry(ctx.0)
                .or_default()
                .insert(sem, rgba);
        } else {
            apply_token_override(&mut theme, tok.token_name.as_str(), tok.color);
        }
        let _ = decode_surface_level(0);
    }
}

/// Propagates [`InheritableThemeTextColor`] down [`ThemedText`] descendant subtrees whenever
/// [`UiTheme`] or [`ThemeContext`] changes (workaround for Bevy `0.20.1` `#26488`), and updates
/// [`ThemeBackgroundColor`], [`ThemeBorderColor`], and [`ThemeTextColor`] in headless or full apps.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn propagate_inherited_theme_text_colors(
    mut commands: Commands,
    theme: Res<UiTheme>,
    mut q_bg: Query<(&mut BackgroundColor, &ThemeBackgroundColor, Option<&ThemeContext>)>,
    mut q_bd: Query<(&mut BorderColor, &ThemeBorderColor, Option<&ThemeContext>)>,
    mut q_direct: Query<(Entity, &mut TextColor, &ThemeTextColor, Option<&ThemeContext>)>,
    mut q_inh: Query<(
        Entity,
        &InheritableThemeTextColor,
        Option<&ThemeContext>,
        Option<&Children>,
        Option<&mut TextColor>,
    ), Without<ThemeTextColor>>,
    q_ctx_changed: Query<Entity, Changed<ThemeContext>>,
    children_q: Query<&Children>,
    mut text_colors: Query<
        &mut TextColor,
        (
            With<ThemedText>,
            Without<InheritableThemeTextColor>,
            Without<ThemeTextColor>,
        ),
    >,
    stop_q: Query<(), Or<(With<InheritableThemeTextColor>, With<ThemeTextColor>)>>,
    inh_added: Query<Entity, Added<InheritableThemeTextColor>>,
    bg_added: Query<Entity, Added<ThemeBackgroundColor>>,
    bd_added: Query<Entity, Added<ThemeBorderColor>>,
    direct_added: Query<Entity, Added<ThemeTextColor>>,
) {
    let theme_changed = theme.is_changed();
    if theme_changed || !q_ctx_changed.is_empty() || !bg_added.is_empty() {
        for (mut bg, ThemeBackgroundColor(tok), ctx) in &mut q_bg {
            let level = ctx.map(|c| c.0).unwrap_or(SurfaceLevel::Base);
            let want = theme.context_color(tok, level);
            if bg.0 != want {
                bg.0 = want;
            }
        }
    }
    if theme_changed || !q_ctx_changed.is_empty() || !bd_added.is_empty() {
        for (mut bd, ThemeBorderColor(tok), ctx) in &mut q_bd {
            let level = ctx.map(|c| c.0).unwrap_or(SurfaceLevel::Base);
            let want = theme.context_color(tok, level);
            if bd.top != want || bd.right != want || bd.bottom != want || bd.left != want {
                bd.set_all(want);
            }
        }
    }
    if theme_changed || !q_ctx_changed.is_empty() || !direct_added.is_empty() {
        for (_ent, mut tc, ThemeTextColor(tok), ctx) in &mut q_direct {
            let level = ctx.map(|c| c.0).unwrap_or(SurfaceLevel::Base);
            let want = theme.context_color(tok, level);
            if tc.0 != want {
                tc.0 = want;
            }
        }
    }

    if !theme_changed && q_ctx_changed.is_empty() && inh_added.is_empty() {
        return;
    }

    let mut stack = Vec::new();
    for (root, InheritableThemeTextColor(tok), ctx, children_opt, self_tc) in &mut q_inh {
        let level = ctx.map(|c| c.0).unwrap_or(SurfaceLevel::Base);
        let resolved = theme.context_color(tok, level);
        commands
            .entity(root)
            .insert(Propagate(TextColor(resolved)));
        if let Some(mut tc) = self_tc
            && tc.0 != resolved
        {
            tc.0 = resolved;
        }
        if let Some(children) = children_opt {
            stack.extend(children.iter());
        }
        while let Some(child) = stack.pop() {
            if stop_q.contains(child) {
                continue;
            }
            if let Ok(mut tc) = text_colors.get_mut(child)
                && tc.0 != resolved
            {
                tc.0 = resolved;
            }
            if let Ok(grand) = children_q.get(child) {
                stack.extend(grand.iter());
            }
        }
    }
}
