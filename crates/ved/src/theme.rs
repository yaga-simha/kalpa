#![forbid(unsafe_code)]
//! Blender dark-slate color tokens and `bevy_feathers` `UiTheme` configuration for VEd.

use bevy::color::Color;
use bevy::feathers::{dark_theme::create_dark_theme, theme::ThemeProps, tokens::semantic};

/// Translucent panel background (`#1E1E1E` at 92% opacity).
pub(crate) const BG_PANEL: Color = Color::srgba(0.118, 0.118, 0.118, 0.92);
/// Elevated row / card background (`#282828` at 95% opacity).
pub(crate) const BG_SURFACE: Color = Color::srgba(0.157, 0.157, 0.157, 0.95);
/// Sub-header / field background (`#303030`).
pub(crate) const BG_FIELD: Color = Color::srgb(0.188, 0.188, 0.188);
/// Hairline border (`#141414`).
pub(crate) const BORDER: Color = Color::srgb(0.08, 0.08, 0.08);
/// Blender cobalt blue (`#4772B3`) for active tabs and toggles.
pub(crate) const ACCENT_BLUE: Color = Color::srgb(0.278, 0.447, 0.702);
/// Warm orange (`#E87D0D`) for selected bounds, paused badge, and live indicators.
pub(crate) const ACCENT_ORANGE: Color = Color::srgb(0.910, 0.490, 0.051);
/// Alert red (`#D94A4A`) for `LKG Active` compile errors.
pub(crate) const ACCENT_RED: Color = Color::srgb(0.851, 0.290, 0.290);
/// Live green (`#4CAF78`) for active state variants and healthy loads.
pub(crate) const ACCENT_GREEN: Color = Color::srgb(0.298, 0.686, 0.471);
/// Primary label text (`#E5E5E5`).
pub(crate) const TEXT_PRIMARY: Color = Color::srgb(0.898, 0.898, 0.898);
/// Secondary / muted label text (`#9E9E9E`).
pub(crate) const TEXT_MUTED: Color = Color::srgb(0.620, 0.620, 0.620);
/// X axis color (`#E05252`).
pub(crate) const AXIS_X: Color = Color::srgb(0.878, 0.322, 0.322);
/// Y axis color (`#66B856`).
pub(crate) const AXIS_Y: Color = Color::srgb(0.400, 0.722, 0.337);
/// Z axis color (`#4C88E0`).
pub(crate) const AXIS_Z: Color = Color::srgb(0.298, 0.533, 0.878);

/// Builds the Blender Dark-Slate [`ThemeProps`] used by `bevy_feathers` controls in VEd.
pub fn ved_blender_theme() -> ThemeProps {
    let mut theme = create_dark_theme();
    theme
        .semantic_base
        .insert(semantic::SURFACE_WINDOW, BG_PANEL);
    theme
        .semantic_base
        .insert(semantic::SURFACE_PANE_BODY, BG_SURFACE);
    theme
        .semantic_base
        .insert(semantic::SURFACE_PANE_HEADER, BG_PANEL);
    theme
        .semantic_base
        .insert(semantic::SURFACE_SUBPANE_BODY, BG_SURFACE);
    theme
        .semantic_base
        .insert(semantic::SURFACE_SUBPANE_HEADER, BG_FIELD);
    theme
        .semantic_base
        .insert(semantic::SURFACE_GROUP, BG_FIELD);
    theme
        .semantic_base
        .insert(semantic::SURFACE_DIALOG, BG_SURFACE);
    theme
        .semantic_base
        .insert(semantic::SURFACE_MENU, BG_SURFACE);
    theme.semantic_base.insert(semantic::BORDER_DEFAULT, BORDER);
    theme
        .semantic_base
        .insert(semantic::TEXT_DEFAULT, TEXT_PRIMARY);
    theme.semantic_base.insert(semantic::TEXT_DIM, TEXT_MUTED);
    theme
        .semantic_base
        .insert(semantic::FILL_ACCENT_DEFAULT, ACCENT_BLUE);
    theme
        .semantic_base
        .insert(semantic::FILL_ACCENT_HOVER, Color::srgb(0.33, 0.50, 0.76));
    theme
        .semantic_base
        .insert(semantic::FILL_ACCENT_PRESSED, Color::srgb(0.38, 0.55, 0.81));
    theme
        .semantic_base
        .insert(semantic::FILL_SOLID_DEFAULT, BG_FIELD);
    theme
        .semantic_base
        .insert(semantic::FILL_FIELD_DEFAULT, BG_FIELD);
    theme.semantic_base.insert(semantic::AXIS_X, AXIS_X);
    theme.semantic_base.insert(semantic::AXIS_Y, AXIS_Y);
    theme.semantic_base.insert(semantic::AXIS_Z, AXIS_Z);
    theme
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ved_blender_theme_registers_all_semantic_tokens() {
        let theme = ved_blender_theme();
        let expected = [
            (&semantic::SURFACE_WINDOW, BG_PANEL),
            (&semantic::SURFACE_PANE_BODY, BG_SURFACE),
            (&semantic::SURFACE_PANE_HEADER, BG_PANEL),
            (&semantic::SURFACE_SUBPANE_BODY, BG_SURFACE),
            (&semantic::SURFACE_SUBPANE_HEADER, BG_FIELD),
            (&semantic::SURFACE_GROUP, BG_FIELD),
            (&semantic::SURFACE_DIALOG, BG_SURFACE),
            (&semantic::SURFACE_MENU, BG_SURFACE),
            (&semantic::BORDER_DEFAULT, BORDER),
            (&semantic::TEXT_DEFAULT, TEXT_PRIMARY),
            (&semantic::TEXT_DIM, TEXT_MUTED),
            (&semantic::FILL_ACCENT_DEFAULT, ACCENT_BLUE),
            (&semantic::FILL_ACCENT_HOVER, Color::srgb(0.33, 0.50, 0.76)),
            (
                &semantic::FILL_ACCENT_PRESSED,
                Color::srgb(0.38, 0.55, 0.81),
            ),
            (&semantic::FILL_SOLID_DEFAULT, BG_FIELD),
            (&semantic::FILL_FIELD_DEFAULT, BG_FIELD),
            (&semantic::AXIS_X, AXIS_X),
            (&semantic::AXIS_Y, AXIS_Y),
            (&semantic::AXIS_Z, AXIS_Z),
        ];

        for (token, color) in expected {
            let actual = theme.semantic_base.get(token);
            assert_eq!(actual, Some(&color), "token {token:?} mismatch");
        }
    }
}
