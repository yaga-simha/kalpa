# Verified Bevy `0.20.1` `bevy_feathers` Starter UI Cheatsheet (For `examples/sandbox`)

Extracted verbatim from `bevy_feathers-0.20.1`, `bevy_ui_widgets-0.20.1`, and `bevy_scene-0.20.1` in Cargo's registry cache.
Use ONLY in `examples/sandbox` (starter game/app HUD built on native `bevy_feathers` alongside `KalpaPlugin`; NEVER add UI crates to `kalpa_runtime` and NEVER use `bevy_egui`). Note: Bevy `0.20.1` `bevy_feathers` requires `"custom_cursor"` alongside `"bevy_winit"` so `CursorIcon::Custom` compiles cleanly.

---

## `SceneComponent` (`@Feathers*` + `bsn!`) Pattern (`bevy_feathers 0.20.1`)

In Bevy `0.20.1`, Feathers controls are **`#[derive(SceneComponent)]`** structs spawned via **`commands.queue_spawn_scene(bsn! { ... })`** using **`@FeathersButton { @prop: ... }`** and inline **`on(|ev: On<E>, ...| { ... })`** observers (NOT Bevy 0.17 function constructors!).

### Exact Imports & Plugin Setup
```rust
use bevy::prelude::*;
use bevy::feathers::{
    FeathersPlugins,
    controls::{
        ButtonVariant, FeathersButton, FeathersCheckbox,
        FeathersSlider, FeathersToggleSwitch,
    },
    dark_theme::create_dark_theme,
    display::caption,
    rounded_corners::RoundedCorners,
    theme::{ThemeBackgroundColor, UiTheme},
    tokens,
};
use bevy::scene::prelude::*;
use bevy::ui_widgets::{
    Activate, Checked, SliderRange, SliderValue, ValueChange,
    checkbox_self_update, observe, slider_self_update,
};

// In sandbox App setup:
app.add_plugins(FeathersPlugins)
   .insert_resource(UiTheme(create_dark_theme()));
```

### Exact `ValueChange<T>` & `Activate` Fields (`bevy_ui_widgets 0.20.1`)
- `Activate { pub entity: Entity }`
- `ValueChange<T> { pub source: Entity, pub value: T, pub is_final: bool }`
- Built-in self-updater signature: `pub fn slider_self_update(value_change: On<ValueChange<f32>>, mut commands: Commands)`

### Exact Spawning Pattern (Verified From `bevy_feathers-0.20.1/src/controls/color_input.rs`)
```rust
// Button emitting `On<Activate>`:
commands.queue_spawn_scene(bsn! {
    @FeathersButton {
        @variant: ButtonVariant::Primary,
        @caption: bsn! { @caption("Play / Pause") },
        @corners: RoundedCorners::All,
    }
    on(|_ev: On<Activate>, mut transport: ResMut<SimTransport>| {
        transport.paused = !transport.paused;
    })
});

// Slider emitting `On<ValueChange<f32>>`:
commands.queue_spawn_scene(bsn! {
    @FeathersSlider {
        @min: 0.0,
        @max: 1.0,
    }
    SliderValue(0.25)
    on(slider_self_update)
    on(|ev: On<ValueChange<f32>>, mut q: Query<&mut SurfaceParams>| {
        for mut surf in &mut q {
            surf.roughness = ev.value;
        }
    })
});
```
*(For non-`bsn!` plain entity spawns, `bevy::ui_widgets::observe(handler)` attaches an observer as a `Bundle` effect.)*
