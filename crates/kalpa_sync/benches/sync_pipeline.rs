#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for `kalpa_sync`:
//! - `bevy_pbr`: `SurfaceMaterialKey` hashing, `sync_surface_materials` (1k/10k static dedup,
//!   10% COW fork, 100% animated owned in-place, 0% no-op), 1k-entity mesh/light/camera sync,
//!   and apples-to-apples Native `Assets<StandardMaterial>` vs `KalpaSyncPlugin` sync.
//! - `bevy_ui`: 1k-entity `UiLayout` + `UiStyle` + `UiTextContent` + `UiShaderParams` COW sync.
//! - `bevy_feathers`: 250-entity `UiPane` + `UiButton` + `UiSlider` + `UiCheckbox` + `UiToggleSwitch` sync.

#[cfg(any(feature = "bevy_pbr", feature = "bevy_ui", feature = "bevy_feathers"))]
mod bench_impl {
    use std::hint::black_box;

    use bevy_app::prelude::*;
    use bevy_ecs::prelude::*;
    use criterion::{BatchSize, BenchmarkId, Criterion};
    use kalpa_sync::KalpaSyncPlugin;

    fn build_sync_app() -> App {
        let mut app = App::new();
        #[cfg(feature = "bevy_pbr")]
        {
            app.insert_resource(bevy_asset::Assets::<kalpa_sync::AbstractMaterial>::default());
            app.insert_resource(bevy_asset::Assets::<bevy_mesh::Mesh>::default());
        }
        #[cfg(feature = "bevy_ui")]
        {
            app.insert_resource(bevy_asset::Assets::<kalpa_sync::AbstractUiMaterial>::default());
            app.init_resource::<bevy_ui::UiScale>();
            app.init_resource::<bevy_input_focus::InputFocus>();
            app.init_resource::<bevy_input_focus::InputFocusVisible>();
        }
        app.add_plugins(KalpaSyncPlugin);
        app
    }

    #[cfg(feature = "bevy_pbr")]
    mod pbr_benches {
        use super::*;
        use bevy_asset::Assets;
        use bevy_color::Color;
        use bevy_pbr::{MeshMaterial3d, StandardMaterial};
        use kalpa_abi::InlineStr;
        use kalpa_sync::{
            AbstractMaterial, CameraParams, LightParams, MeshSource, OwnedMaterialHandle,
            ShaderUniforms, SurfaceAssets, SurfaceMaterialKey, SurfaceParams,
        };

        pub(super) fn bench_surface_material_key(c: &mut Criterion) {
            let mut group = c.benchmark_group("surface_material_key_from_components");

            let surface = SurfaceParams {
                base_color: [0.25, 0.5, 0.75, 1.0],
                emissive: [-0.0, 0.1, 0.2, 1.0],
                metallic: -0.0,
                roughness: 0.4,
                shader_defs: 7,
                ..Default::default()
            };
            let uniforms = ShaderUniforms {
                params: [[1.0, -0.0, 2.0, 3.0]; 8],
            };
            let assets = SurfaceAssets {
                vert_shader: InlineStr::from_str_trunc("shaders/custom.vert.wesl"),
                frag_shader: InlineStr::from_str_trunc("shaders/custom.frag.wesl"),
                tex_paths: [
                    InlineStr::from_str_trunc("textures/albedo.png"),
                    InlineStr::from_str_trunc("textures/normal.png"),
                    InlineStr::default(),
                    InlineStr::default(),
                ],
            };

            group.bench_function("surface_only", |b| {
                b.iter(|| {
                    black_box(SurfaceMaterialKey::from_components(
                        black_box(&surface),
                        None,
                        None,
                    ))
                });
            });

            group.bench_function("with_uniforms_and_assets", |b| {
                b.iter(|| {
                    black_box(SurfaceMaterialKey::from_components(
                        black_box(&surface),
                        Some(black_box(&uniforms)),
                        Some(black_box(&assets)),
                    ))
                });
            });

            group.finish();
        }

        pub(super) fn bench_sync_surface_materials(c: &mut Criterion) {
            let mut group = c.benchmark_group("sync_surface_materials");
            group.sample_size(20);

            for &count in &[1_000usize, 10_000] {
                group.bench_with_input(
                    BenchmarkId::new("cold_static_dedup", count),
                    &count,
                    |b, &n| {
                        b.iter_batched(
                            || {
                                let mut app = build_sync_app();
                                let batch: Vec<_> = (0..n)
                                    .map(|i| SurfaceParams {
                                        metallic: (i % 8) as f32 * 0.125,
                                        ..Default::default()
                                    })
                                    .collect();
                                app.world_mut().spawn_batch(batch);
                                app
                            },
                            |mut app| {
                                app.update();
                                app
                            },
                            BatchSize::PerIteration,
                        );
                    },
                );

                group.bench_with_input(
                    BenchmarkId::new("cow_fork_10_percent", count),
                    &count,
                    |b, &n| {
                        b.iter_batched(
                            || {
                                let mut app = build_sync_app();
                                let entities: Vec<Entity> = (0..n)
                                    .map(|i| {
                                        app.world_mut()
                                            .spawn(SurfaceParams {
                                                metallic: (i % 8) as f32 * 0.125,
                                                ..Default::default()
                                            })
                                            .id()
                                    })
                                    .collect();
                                app.update();
                                for (idx, &e) in entities.iter().enumerate() {
                                    if idx % 10 == 0
                                        && let Some(mut s) =
                                            app.world_mut().get_mut::<SurfaceParams>(e)
                                    {
                                        s.roughness = 0.25;
                                    }
                                }
                                app
                            },
                            |mut app| {
                                app.update();
                                app
                            },
                            BatchSize::PerIteration,
                        );
                    },
                );

                let mut owned_app = build_sync_app();
                let owned_entities: Vec<Entity> = (0..count)
                    .map(|_| owned_app.world_mut().spawn(SurfaceParams::default()).id())
                    .collect();
                owned_app.update();
                for &e in &owned_entities {
                    if let Some(mut s) = owned_app.world_mut().get_mut::<SurfaceParams>(e) {
                        s.metallic = 0.5;
                    }
                }
                owned_app.update();
                assert_eq!(
                    owned_app
                        .world_mut()
                        .query::<&OwnedMaterialHandle>()
                        .iter(owned_app.world())
                        .count(),
                    count,
                    "expected all entities to own material handles before animated bench"
                );

                let mut phase = 0.0_f32;
                group.bench_with_input(
                    BenchmarkId::new("animated_owned_in_place_100_percent", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            phase = if phase < 0.5 { 0.75 } else { 0.25 };
                            for &e in &owned_entities {
                                if let Some(mut s) =
                                    owned_app.world_mut().get_mut::<SurfaceParams>(e)
                                {
                                    s.roughness = phase;
                                }
                            }
                            owned_app.update();
                        });
                    },
                );

                let mut noop_app = build_sync_app();
                let noop_batch: Vec<_> = (0..count).map(|_| SurfaceParams::default()).collect();
                noop_app.world_mut().spawn_batch(noop_batch);
                noop_app.update();
                assert_eq!(
                    noop_app
                        .world_mut()
                        .query::<&MeshMaterial3d<AbstractMaterial>>()
                        .iter(noop_app.world())
                        .count(),
                    count
                );

                group.bench_with_input(
                    BenchmarkId::new("noop_0_percent_changed", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            noop_app.update();
                        });
                    },
                );
            }

            group.finish();
        }

        pub(super) fn bench_scene_sync_1000(c: &mut Criterion) {
            let mut group = c.benchmark_group("scene_sync_1000");

            group.bench_function("sync_meshes_1000", |b| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let batch: Vec<_> = (0..1_000usize)
                            .map(|i| MeshSource {
                                kind: (i % 4) as u8,
                                dims: [1.0, 1.5, 2.0, 0.0],
                                ..Default::default()
                            })
                            .collect();
                        app.world_mut().spawn_batch(batch);
                        app
                    },
                    |mut app| {
                        app.update();
                        app
                    },
                    BatchSize::PerIteration,
                );
            });

            let mut lights_app = build_sync_app();
            let light_entities: Vec<Entity> = (0..1_000usize)
                .map(|i| {
                    lights_app
                        .world_mut()
                        .spawn(LightParams {
                            kind: (i % 3) as u8,
                            ..Default::default()
                        })
                        .id()
                })
                .collect();
            lights_app.update();

            let mut light_intensity = 1000.0_f32;
            group.bench_function("sync_lights_1000", |b| {
                b.iter(|| {
                    light_intensity = if light_intensity < 1500.0 {
                        2000.0
                    } else {
                        1000.0
                    };
                    for &e in &light_entities {
                        if let Some(mut lp) = lights_app.world_mut().get_mut::<LightParams>(e) {
                            lp.intensity = light_intensity;
                        }
                    }
                    lights_app.update();
                });
            });

            let mut cameras_app = build_sync_app();
            let camera_entities: Vec<Entity> = (0..1_000usize)
                .map(|_| cameras_app.world_mut().spawn(CameraParams::default()).id())
                .collect();
            cameras_app.update();

            let mut fov = 45.0_f32;
            group.bench_function("sync_cameras_1000", |b| {
                b.iter(|| {
                    fov = if fov < 60.0 { 75.0 } else { 45.0 };
                    for &e in &camera_entities {
                        if let Some(mut cp) = cameras_app.world_mut().get_mut::<CameraParams>(e) {
                            cp.fov_deg = fov;
                        }
                    }
                    cameras_app.update();
                });
            });

            group.finish();
        }

        #[derive(Resource, Default)]
        struct BenchPhase {
            val: f32,
        }

        fn native_animate_std_materials_sys(
            mut phase: ResMut<BenchPhase>,
            mut mats: ResMut<Assets<StandardMaterial>>,
            q: Query<&MeshMaterial3d<StandardMaterial>>,
        ) {
            phase.val = if phase.val < 0.5 { 0.75 } else { 0.25 };
            let r = phase.val;
            let c = Color::linear_rgba(r, 0.5, 1.0 - r, 1.0);
            for handle in &q {
                if let Some(mut mat) = mats.get_mut(&handle.0) {
                    mat.perceptual_roughness = r;
                    mat.base_color = c;
                }
            }
        }

        fn kalpa_animate_surface_params_sys(
            mut phase: ResMut<BenchPhase>,
            mut q: Query<&mut SurfaceParams>,
        ) {
            phase.val = if phase.val < 0.5 { 0.75 } else { 0.25 };
            let r = phase.val;
            let c = [r, 0.5, 1.0 - r, 1.0];
            for mut s in &mut q {
                s.roughness = r;
                s.base_color = c;
            }
        }

        pub(super) fn bench_native_vs_kalpa_sync_materials(c: &mut Criterion) {
            let mut group = c.benchmark_group("native_vs_kalpa_sync_materials");
            group.sample_size(20);

            for &count in &[1_000usize, 10_000] {
                let mut nat_anim = App::new();
                nat_anim.insert_resource(Assets::<StandardMaterial>::default());
                nat_anim.init_resource::<BenchPhase>();
                nat_anim.add_systems(Update, native_animate_std_materials_sys);
                let handles: Vec<MeshMaterial3d<StandardMaterial>> = {
                    let mut assets = nat_anim
                        .world_mut()
                        .resource_mut::<Assets<StandardMaterial>>();
                    (0..count)
                        .map(|_| MeshMaterial3d(assets.add(StandardMaterial::default())))
                        .collect()
                };
                nat_anim.world_mut().spawn_batch(handles);
                nat_anim.update();

                // Verify parity after 1 animated frame.
                let nat_phase = nat_anim.world().resource::<BenchPhase>().val;
                let nat_first_h = nat_anim
                    .world_mut()
                    .query::<&MeshMaterial3d<StandardMaterial>>()
                    .iter(nat_anim.world())
                    .next()
                    .expect("native handle")
                    .0
                    .clone();
                let nat_mat = nat_anim
                    .world()
                    .resource::<Assets<StandardMaterial>>()
                    .get(&nat_first_h)
                    .expect("native mat");
                assert!((nat_mat.perceptual_roughness - nat_phase).abs() < 1e-6);

                group.bench_with_input(
                    BenchmarkId::new("native_animated_standard_material", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            black_box(&mut nat_anim).update();
                        });
                    },
                );

                let mut kalpa_anim = build_sync_app();
                kalpa_anim.init_resource::<BenchPhase>();
                let entities: Vec<Entity> = (0..count)
                    .map(|_| kalpa_anim.world_mut().spawn(SurfaceParams::default()).id())
                    .collect();
                kalpa_anim.update();
                for &e in &entities {
                    if let Some(mut s) = kalpa_anim.world_mut().get_mut::<SurfaceParams>(e) {
                        s.metallic = 0.5;
                    }
                }
                kalpa_anim.update();
                kalpa_anim.add_systems(Update, kalpa_animate_surface_params_sys);
                kalpa_anim.update();

                let k_phase = kalpa_anim.world().resource::<BenchPhase>().val;
                let k_first_h = kalpa_anim
                    .world()
                    .get::<MeshMaterial3d<AbstractMaterial>>(entities[0])
                    .expect("kalpa material handle")
                    .0
                    .clone();
                let k_mat = kalpa_anim
                    .world()
                    .resource::<Assets<AbstractMaterial>>()
                    .get(&k_first_h)
                    .expect("kalpa abstract mat");
                assert!((k_mat.base.perceptual_roughness - k_phase).abs() < 1e-6);

                group.bench_with_input(
                    BenchmarkId::new("kalpa_sync_animated_surface_params", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            black_box(&mut kalpa_anim).update();
                        });
                    },
                );

                let mut nat_noop = App::new();
                nat_noop.insert_resource(Assets::<StandardMaterial>::default());
                let noop_handles: Vec<MeshMaterial3d<StandardMaterial>> = {
                    let mut assets = nat_noop
                        .world_mut()
                        .resource_mut::<Assets<StandardMaterial>>();
                    let shared = assets.add(StandardMaterial::default());
                    (0..count).map(|_| MeshMaterial3d(shared.clone())).collect()
                };
                nat_noop.world_mut().spawn_batch(noop_handles);
                nat_noop.update();
                group.bench_with_input(
                    BenchmarkId::new("native_static_noop_0pct", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            black_box(&mut nat_noop).update();
                        });
                    },
                );

                let mut kalpa_noop = build_sync_app();
                let batch: Vec<_> = (0..count).map(|_| SurfaceParams::default()).collect();
                kalpa_noop.world_mut().spawn_batch(batch);
                kalpa_noop.update();
                group.bench_with_input(
                    BenchmarkId::new("kalpa_sync_static_noop_0pct", count),
                    &count,
                    |b, _| {
                        b.iter(|| {
                            black_box(&mut kalpa_noop).update();
                        });
                    },
                );
            }

            group.finish();
        }
    }

    #[cfg(feature = "bevy_ui")]
    mod ui_benches {
        use super::*;
        use bevy_ui::widget::Text;
        use bevy_ui::{BackgroundColor, Node, Val};
        use bevy_ui_render::prelude::MaterialNode;
        use kalpa_abi::InlineStr;
        use kalpa_sync::{
            AbstractUiMaterial, UiLayout, UiPool, UiShaderParams, UiStyle, UiTextContent,
            UiTextParams, UiVal,
        };

        pub(super) fn bench_ui_sync(c: &mut Criterion) {
            let mut group = c.benchmark_group("ui_sync_1000");
            group.sample_size(20);
            const N: usize = 1_000;

            // 1. Cold spawn + layout/style/text sync
            group.bench_function("cold_layout_style_text_1000", |b| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let handles: Vec<_> = {
                            let mut pool = app.world_mut().resource_mut::<UiPool>();
                            (0..N)
                                .map(|i| {
                                    let h = pool.alloc_text();
                                    let _ = pool.set_text(h, &format!("Row {i}"));
                                    h
                                })
                                .collect()
                        };
                        let batch: Vec<_> = handles
                            .into_iter()
                            .map(|h| {
                                (
                                    UiLayout {
                                        width: UiVal::px(180.0),
                                        height: UiVal::px(32.0),
                                        ..Default::default()
                                    },
                                    UiStyle {
                                        bg_color: [0.15, 0.2, 0.28, 1.0],
                                        border_radius: [6.0; 4],
                                        ..Default::default()
                                    },
                                    UiTextParams {
                                        font_size: 1.0,
                                        ..Default::default()
                                    },
                                    UiTextContent {
                                        text: InlineStr::default(),
                                        pool_handle: h,
                                        _pad: 0,
                                    },
                                )
                            })
                            .collect();
                        app.world_mut().spawn_batch(batch);
                        app
                    },
                    |mut app| {
                        app.update();
                        app
                    },
                    BatchSize::PerIteration,
                );
            });

            // 2. Animated 100% layout + style + text update per frame
            let mut anim_app = build_sync_app();
            let anim_entities: Vec<Entity> = (0..N)
                .map(|i| {
                    anim_app
                        .world_mut()
                        .spawn((
                            UiLayout {
                                width: UiVal::px(160.0),
                                height: UiVal::px(28.0),
                                ..Default::default()
                            },
                            UiStyle {
                                bg_color: [0.2, 0.25, 0.35, 1.0],
                                ..Default::default()
                            },
                            UiTextParams::default(),
                            UiTextContent {
                                text: InlineStr::from_str_trunc(&format!("Item {i}")),
                                ..Default::default()
                            },
                        ))
                        .id()
                })
                .collect();
            anim_app.update();
            assert_eq!(
                anim_app
                    .world()
                    .get::<Node>(anim_entities[0])
                    .expect("Node")
                    .width,
                Val::Px(160.0)
            );
            assert!(
                anim_app
                    .world()
                    .get::<BackgroundColor>(anim_entities[0])
                    .is_some()
            );
            assert_eq!(
                anim_app
                    .world()
                    .get::<Text>(anim_entities[0])
                    .expect("Text")
                    .0,
                "Item 0"
            );

            let mut toggle = false;
            group.bench_function("animated_layout_style_1000", |b| {
                b.iter(|| {
                    toggle = !toggle;
                    let w = if toggle { 200.0 } else { 160.0 };
                    let c = if toggle {
                        [0.3, 0.5, 0.8, 1.0]
                    } else {
                        [0.2, 0.25, 0.35, 1.0]
                    };
                    for &e in &anim_entities {
                        if let Some(mut l) = anim_app.world_mut().get_mut::<UiLayout>(e) {
                            l.width = UiVal::px(w);
                        }
                        if let Some(mut s) = anim_app.world_mut().get_mut::<UiStyle>(e) {
                            s.bg_color = c;
                        }
                    }
                    anim_app.update();
                });
            });

            // 3. Steady-state 0% changed no-op
            let mut noop_app = build_sync_app();
            let noop_batch: Vec<_> = (0..N)
                .map(|i| {
                    (
                        UiLayout::default(),
                        UiStyle::default(),
                        UiTextParams::default(),
                        UiTextContent {
                            text: InlineStr::from_str_trunc(&format!("Static {i}")),
                            ..Default::default()
                        },
                    )
                })
                .collect();
            noop_app.world_mut().spawn_batch(noop_batch);
            noop_app.update();
            group.bench_function("noop_0_percent_changed_1000", |b| {
                b.iter(|| {
                    noop_app.update();
                });
            });

            // 4. UI shader material COW fork (10% mutated)
            group.bench_function("ui_shader_material_cow_10pct_1000", |b| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let entities: Vec<Entity> = (0..N)
                            .map(|i| {
                                app.world_mut()
                                    .spawn(UiShaderParams {
                                        color: [(i % 4) as f32 * 0.25, 0.6, 0.9, 1.0],
                                        ..Default::default()
                                    })
                                    .id()
                            })
                            .collect();
                        app.update();
                        assert!(
                            app.world()
                                .get::<MaterialNode<AbstractUiMaterial>>(entities[0])
                                .is_some()
                        );
                        for (idx, &e) in entities.iter().enumerate() {
                            if idx % 10 == 0
                                && let Some(mut sp) = app.world_mut().get_mut::<UiShaderParams>(e)
                            {
                                sp.params[0][0] = 0.75;
                            }
                        }
                        app
                    },
                    |mut app| {
                        app.update();
                        app
                    },
                    BatchSize::PerIteration,
                );
            });

            group.finish();
        }
    }

    #[cfg(feature = "bevy_feathers")]
    mod feathers_benches {
        use super::*;
        use bevy_ecs::hierarchy::ChildOf;
        use bevy_ui::Checked;
        use bevy_ui_widgets::{Button, SliderValue};
        use kalpa_abi::InlineStr;
        use kalpa_sync::{
            UiButton, UiCheckbox, UiPane, UiSlider, UiSlot, UiToggleSwitch,
        };

        pub(super) fn bench_feathers_sync(c: &mut Criterion) {
            let mut group = c.benchmark_group("feathers_sync_250");
            group.sample_size(20);
            const N: usize = 250;

            // 1. Cold widget sync (pane + slotted button/slider/checkbox/toggle)
            group.bench_function("cold_widgets_and_panes_250", |b| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let panes: Vec<Entity> = (0..N)
                            .map(|_| app.world_mut().spawn(UiPane::default()).id())
                            .collect();
                        for (i, &pane) in panes.iter().enumerate() {
                            app.world_mut().spawn((
                                ChildOf(pane),
                                UiSlot {
                                    slot: UiSlot::BODY,
                                    ..Default::default()
                                },
                                UiButton {
                                    label: InlineStr::from_str_trunc(&format!("Btn {i}")),
                                    ..Default::default()
                                },
                            ));
                            app.world_mut().spawn((
                                ChildOf(pane),
                                UiSlot {
                                    slot: UiSlot::BODY,
                                    ..Default::default()
                                },
                                UiSlider {
                                    value: 0.5,
                                    min: 0.0,
                                    max: 1.0,
                                    step: 0.05,
                                    precision: 2,
                                    ..Default::default()
                                },
                            ));
                        }
                        app
                    },
                    |mut app| {
                        app.update();
                        app
                    },
                    BatchSize::PerIteration,
                );
            });

            // 2. Animated sliders & toggle switches (two-way anti-ping-pong sync)
            let mut anim_app = build_sync_app();
            let widgets: Vec<Entity> = (0..N)
                .map(|_| {
                    anim_app
                        .world_mut()
                        .spawn((
                            UiButton {
                                label: InlineStr::from_str_trunc("Action"),
                                ..Default::default()
                            },
                            UiSlider {
                                value: 0.25,
                                min: 0.0,
                                max: 1.0,
                                step: 0.05,
                                precision: 2,
                                ..Default::default()
                            },
                            UiCheckbox {
                                label: InlineStr::from_str_trunc("Enable"),
                                checked: 0,
                                ..Default::default()
                            },
                            UiToggleSwitch {
                                checked: 0,
                                ..Default::default()
                            },
                        ))
                        .id()
                })
                .collect();
            anim_app.update();
            assert!(anim_app.world().get::<Button>(widgets[0]).is_some());
            assert_eq!(
                anim_app
                    .world()
                    .get::<SliderValue>(widgets[0])
                    .map(|v| v.0),
                Some(0.25)
            );
            assert!(!anim_app.world().entity(widgets[0]).contains::<Checked>());

            let mut phase = false;
            group.bench_function("animated_sliders_toggles_250", |b| {
                b.iter(|| {
                    phase = !phase;
                    let v = if phase { 0.75 } else { 0.25 };
                    let ch = u8::from(phase);
                    for &e in &widgets {
                        if let Some(mut sl) = anim_app.world_mut().get_mut::<UiSlider>(e) {
                            sl.value = v;
                        }
                        if let Some(mut tg) = anim_app.world_mut().get_mut::<UiToggleSwitch>(e) {
                            tg.checked = ch;
                        }
                    }
                    anim_app.update();
                });
            });

            // 3. Steady-state 0% changed no-op
            let mut noop_app = build_sync_app();
            let noop_batch: Vec<_> = (0..N)
                .map(|_| {
                    (
                        UiButton {
                            label: InlineStr::from_str_trunc("Idle"),
                            ..Default::default()
                        },
                        UiSlider {
                            value: 0.5,
                            min: 0.0,
                            max: 1.0,
                            ..Default::default()
                        },
                        UiToggleSwitch::default(),
                    )
                })
                .collect();
            noop_app.world_mut().spawn_batch(noop_batch);
            noop_app.update();
            group.bench_function("noop_0_percent_changed_250", |b| {
                b.iter(|| {
                    noop_app.update();
                });
            });

            group.finish();
        }
    }

    pub(crate) fn run_all(c: &mut Criterion) {
        #[cfg(feature = "bevy_pbr")]
        {
            pbr_benches::bench_surface_material_key(c);
            pbr_benches::bench_sync_surface_materials(c);
            pbr_benches::bench_scene_sync_1000(c);
            pbr_benches::bench_native_vs_kalpa_sync_materials(c);
        }
        #[cfg(feature = "bevy_ui")]
        {
            ui_benches::bench_ui_sync(c);
        }
        #[cfg(feature = "bevy_feathers")]
        {
            feathers_benches::bench_feathers_sync(c);
        }
    }
}

#[cfg(any(feature = "bevy_pbr", feature = "bevy_ui", feature = "bevy_feathers"))]
criterion::criterion_group!(benches, bench_impl::run_all);

#[cfg(any(feature = "bevy_pbr", feature = "bevy_ui", feature = "bevy_feathers"))]
criterion::criterion_main!(benches);

#[cfg(not(any(feature = "bevy_pbr", feature = "bevy_ui", feature = "bevy_feathers")))]
fn main() {}
