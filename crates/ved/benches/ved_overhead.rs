#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for VEd runtime overlay and inspector overhead:
//! - `ved_blender_theme` construction
//! - Headless `VedPlugin` collapsed idle frame (`open == false`) vs expanded `10 Hz` refresh across
//!   1,000 and 10,000 entities (proving `O(archetypes)` scaling)
//! - `VedInputFocus` arbitration and `InspectorEulerCache` update cost

use std::hint::black_box;
use std::time::Duration;

use bevy::a11y::AccessibilityPlugin;
use bevy::asset::AssetPlugin;
use bevy::gizmos::GizmoPlugin;
use bevy::input::InputPlugin;
use bevy::input_focus::{InputDispatchPlugin, InputFocus, InputFocusPlugin};
use bevy::mesh::MeshPlugin;
use bevy::picking::DefaultPickingPlugins;
use bevy::prelude::*;
use bevy::scene::ScenePlugin;
use bevy::state::app::StatesPlugin;
use bevy::text::{EditableText, TextPlugin};
use bevy::time::TimeUpdateStrategy;
use bevy::ui::UiPlugin;
use bevy::ui_widgets::UiWidgetsPlugins;
use bevy::window::{ExitCondition, WindowPlugin};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_abi::InlineStr;
use kalpa_runtime::{EntityName, KalpaPlugin, SurfaceParams};
use ved::{InspectorEulerCache, VedInputFocus, VedPlugin, VedState, VedTab, ved_blender_theme};

fn new_headless_ved_app(start_open: bool, dt_ms: u64) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        ScenePlugin,
        TransformPlugin,
        InputPlugin,
        InputFocusPlugin,
        InputDispatchPlugin,
        WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..Default::default()
        },
        AccessibilityPlugin,
        TextPlugin,
    ));
    app.add_plugins((
        MeshPlugin,
        UiPlugin,
        UiWidgetsPlugins,
        DefaultPickingPlugins,
        GizmoPlugin,
        StatesPlugin,
    ));
    app.init_asset::<Shader>();
    app.init_asset::<Image>();
    app.init_asset::<TextureAtlasLayout>();
    app.add_plugins((
        KalpaPlugin::default(),
        VedPlugin {
            start_open,
            ..Default::default()
        },
    ));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        dt_ms,
    )));
    app
}

fn spawn_bench_entities(world: &mut World, count: usize) -> Entity {
    let mut first = None;
    for i in 0..count {
        let mut e = world.spawn((
            Transform::from_xyz(i as f32 * 0.1, 1.0, 0.0),
            GlobalTransform::default(),
            SurfaceParams::default(),
        ));
        if i == 0 {
            e.insert(EntityName(InlineStr::<64>::from_str_trunc("BenchFocus")));
            first = Some(e.id());
        }
    }
    first.unwrap_or(Entity::PLACEHOLDER)
}

fn bench_theme_construction(c: &mut Criterion) {
    c.bench_function("ved_blender_theme", |b| {
        b.iter(|| black_box(ved_blender_theme()));
    });
}

fn bench_headless_frame_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("ved_headless_frame");
    group.sample_size(20);

    for entity_count in [1_000usize, 10_000usize] {
        // 1. Collapsed idle frame (open == false, 60 Hz dt)
        let mut collapsed_app = new_headless_ved_app(false, 16);
        let selected = spawn_bench_entities(collapsed_app.world_mut(), entity_count);
        collapsed_app
            .world_mut()
            .resource_mut::<VedState>()
            .selected = Some(selected);
        for _ in 0..3 {
            collapsed_app.update();
        }
        group.bench_with_input(
            BenchmarkId::new("collapsed_idle", entity_count),
            &entity_count,
            |b, _| {
                b.iter(|| {
                    collapsed_app.update();
                    black_box(collapsed_app.world().resource::<VedInputFocus>());
                });
            },
        );

        // 2. Expanded steady-state 10 Hz refresh (open == true, dt = 110 ms so 10 Hz fires every frame)
        let mut expanded_app = new_headless_ved_app(true, 110);
        let selected = spawn_bench_entities(expanded_app.world_mut(), entity_count);
        {
            let mut state = expanded_app.world_mut().resource_mut::<VedState>();
            state.selected = Some(selected);
            state.active_tab = VedTab::Entity;
        }
        for _ in 0..3 {
            expanded_app.update();
        }
        group.bench_with_input(
            BenchmarkId::new("expanded_10hz_refresh", entity_count),
            &entity_count,
            |b, _| {
                b.iter(|| {
                    expanded_app.update();
                    black_box(expanded_app.world().resource::<VedState>().open);
                });
            },
        );

        // 3. Forced O(archetypes) picker rebuild across 1,000 vs 10,000 entities
        let mut toggle_filter = false;
        group.bench_with_input(
            BenchmarkId::new("expanded_picker_rebuild", entity_count),
            &entity_count,
            |b, _| {
                b.iter(|| {
                    toggle_filter = !toggle_filter;
                    expanded_app
                        .world_mut()
                        .resource_mut::<VedState>()
                        .entity_filter = if toggle_filter {
                        "Bench".to_owned()
                    } else {
                        String::new()
                    };
                    expanded_app.update();
                    black_box(&expanded_app.world().resource::<VedState>().entity_filter);
                });
            },
        );
    }

    group.finish();
}

fn bench_input_focus_and_euler_cache(c: &mut Criterion) {
    // 1. VedInputFocus 3-state arbitration via headless PreUpdate
    let mut focus_app = new_headless_ved_app(true, 16);
    let text_ent = focus_app
        .world_mut()
        .spawn((Node::default(), EditableText::new("filter")))
        .id();
    for _ in 0..2 {
        focus_app.update();
    }

    let mut step = 0u64;
    c.bench_function("ved_input_focus_arbitration", |b| {
        b.iter(|| {
            step = step.wrapping_add(1);
            match step % 3 {
                0 => {
                    focus_app.world_mut().resource_mut::<InputFocus>().clear();
                    focus_app.world_mut().resource_mut::<VedState>().detach_cam = false;
                }
                1 => {
                    focus_app.world_mut().resource_mut::<InputFocus>().clear();
                    focus_app.world_mut().resource_mut::<VedState>().detach_cam = true;
                }
                _ => {
                    focus_app
                        .world_mut()
                        .resource_mut::<InputFocus>()
                        .set(text_ent, bevy::input_focus::FocusCause::Navigated);
                }
            }
            focus_app.update();
            black_box(*focus_app.world().resource::<VedInputFocus>());
        });
    });

    // 2. InspectorEulerCache hit + miss updates across gimbal boundaries
    let mut cache = InspectorEulerCache::default();
    let entity = Entity::from_raw_u32(1).unwrap_or(Entity::PLACEHOLDER);
    let q_gimbal = Quat::from_euler(EulerRot::YXZ, 0.25, 89.5_f32.to_radians(), -0.4);
    let q_other = Quat::from_euler(EulerRot::YXZ, 1.1, -89.9_f32.to_radians(), 0.75);
    c.bench_function("inspector_euler_cache_hit", |b| {
        cache.sync_from_quat(entity, q_gimbal);
        b.iter(|| black_box(cache.ensure_for(black_box(entity), black_box(q_gimbal))));
    });
    c.bench_function("inspector_euler_cache_miss", |b| {
        let mut flip = false;
        b.iter(|| {
            flip = !flip;
            let q = if flip { q_gimbal } else { q_other };
            black_box(cache.ensure_for(black_box(entity), black_box(q)));
        });
    });
}

criterion_group!(
    benches,
    bench_theme_construction,
    bench_headless_frame_overhead,
    bench_input_focus_and_euler_cache,
);
criterion_main!(benches);
