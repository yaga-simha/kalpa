#![forbid(unsafe_code)]
//! Comprehensive integration tests for `kalpa_sync` POD components, key normalization,
//! feature-gated sync systems, and schema metadata.

#[test]
fn schema_catalog_and_default_bytes_are_consistent() {
    let enabled = kalpa_sync::schema::sync_type_schemas();
    let disabled = kalpa_sync::schema::disabled_sync_feature_catalog();
    assert!(enabled.len() + disabled.len() >= 23);
    #[cfg(feature = "bevy_ui")]
    assert!(enabled.iter().any(|m| m.name == "UiLayout"));
    #[cfg(not(feature = "bevy_ui"))]
    assert!(disabled.iter().any(|(n, feat)| *n == "UiLayout" && *feat == "bevy_ui"));
    #[cfg(feature = "bevy_feathers")]
    assert!(enabled.iter().any(|m| m.name == "UiButton"));
    #[cfg(not(feature = "bevy_feathers"))]
    assert!(disabled.iter().any(|(n, feat)| *n == "UiButton" && *feat == "bevy_feathers"));
    for meta in &enabled {
        assert_eq!(meta.default_bytes.len(), meta.size as usize);
        assert!(meta.rust_import_path.starts_with("kalpa_sync::"));
        assert_eq!(meta.rust_plugin_path, "kalpa_sync::KalpaSyncPlugin");
    }
}

#[cfg(feature = "bevy_pbr")]
mod pbr_coverage {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use bevy_app::prelude::*;
    use bevy_asset::{AssetApp, AssetPlugin, Assets, Handle};
    use bevy_camera::{Camera, Camera3d, ClearColorConfig, Projection};
    use bevy_color::{Color, LinearRgba};
    use bevy_ecs::prelude::*;
    use bevy_image::Image;
    use bevy_light::{DirectionalLight, PointLight, SpotLight};
    use bevy_material::AlphaMode;
    use bevy_math::{Affine2, Vec2, Vec4};
    use bevy_mesh::{Mesh, Mesh3d};
    use bevy_pbr::MeshMaterial3d;
    use bevy_render::render_resource::Face;
    use bevy_shader::Shader;
    use kalpa_abi::InlineStr;
    use kalpa_sync::{
        AbstractMaterial, CameraParams, KalpaSyncPlugin, LightParams, MeshSource,
        OwnedMaterialHandle, ShaderUniforms, SurfaceAssets, SurfaceMaterialCache,
        SurfaceMaterialKey, SurfaceParams,
    };

    fn headless_sync_app() -> App {
        let mut app = App::new();
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        app.add_plugins(KalpaSyncPlugin);
        app
    }

    fn mat_of(app: &App, entity: Entity) -> &AbstractMaterial {
        let handle = &app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(entity)
            .expect("MeshMaterial3d<AbstractMaterial>")
            .0;
        app.world()
            .resource::<Assets<AbstractMaterial>>()
            .get(handle)
            .expect("AbstractMaterial asset")
    }

    fn hash_key(key: &SurfaceMaterialKey) -> u64 {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn surface_params_alpha_cull_unlit_uv_transform_and_colors() {
        let mut app = headless_sync_app();

        let alpha_cases = [
            (0u8, AlphaMode::Opaque),
            (1u8, AlphaMode::Mask(0.5)),
            (2u8, AlphaMode::Blend),
            (3u8, AlphaMode::Add),
            (255u8, AlphaMode::Opaque),
        ];
        for (byte, expected) in alpha_cases {
            let e = app
                .world_mut()
                .spawn(SurfaceParams {
                    alpha_mode: byte,
                    ..Default::default()
                })
                .id();
            app.update();
            assert_eq!(mat_of(&app, e).base.alpha_mode, expected);
        }

        let cull_cases = [
            (0u8, Some(Face::Back), false),
            (1u8, Some(Face::Front), false),
            (2u8, None, true),
            (255u8, Some(Face::Back), false),
        ];
        for (byte, expected_face, expected_double_sided) in cull_cases {
            let e = app
                .world_mut()
                .spawn(SurfaceParams {
                    cull_mode: byte,
                    ..Default::default()
                })
                .id();
            app.update();
            let mat = mat_of(&app, e);
            assert_eq!(mat.base.cull_mode, expected_face);
            assert_eq!(mat.base.double_sided, expected_double_sided);
            assert_eq!(mat.extension.cull_mode, byte);
        }

        let custom_e = app
            .world_mut()
            .spawn(SurfaceParams {
                base_color: [0.1, 0.2, 0.3, 0.4],
                emissive: [2.0, 3.0, 4.0, 1.0],
                unlit: 7,
                shader_defs: 0xCAFE_BABE,
                uv_scale: [2.0, 3.0],
                uv_offset: [0.25, -0.5],
                ..Default::default()
            })
            .id();
        app.update();

        let custom = mat_of(&app, custom_e);
        assert!(custom.base.unlit);
        assert_eq!(custom.extension.shader_defs, 0xCAFE_BABE);
        assert_eq!(
            custom.base.base_color,
            Color::linear_rgba(0.1, 0.2, 0.3, 0.4)
        );
        assert_eq!(custom.base.emissive, LinearRgba::new(2.0, 3.0, 4.0, 1.0));
        assert_eq!(
            custom.base.uv_transform,
            Affine2::from_scale_angle_translation(Vec2::new(2.0, 3.0), 0.0, Vec2::new(0.25, -0.5))
        );
    }

    #[test]
    fn surface_assets_binds_pbr_slots_only_when_frag_shader_empty() {
        let mut app = App::new();
        app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()));
        app.init_asset::<Shader>();
        app.init_asset::<Image>();
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        app.add_plugins(KalpaSyncPlugin);

        let pbr_e = app
            .world_mut()
            .spawn((
                SurfaceParams::default(),
                SurfaceAssets {
                    vert_shader: InlineStr::default(),
                    frag_shader: InlineStr::default(),
                    tex_paths: [
                        InlineStr::from_str_trunc("textures/albedo.png"),
                        InlineStr::from_str_trunc("textures/normal.png"),
                        InlineStr::from_str_trunc("textures/mr.png"),
                        InlineStr::from_str_trunc("textures/emissive.png"),
                    ],
                },
            ))
            .id();

        let custom_e = app
            .world_mut()
            .spawn((
                SurfaceParams::default(),
                SurfaceAssets {
                    vert_shader: InlineStr::default(),
                    frag_shader: InlineStr::from_str_trunc("shaders/custom.wesl"),
                    tex_paths: [
                        InlineStr::from_str_trunc("textures/albedo.png"),
                        InlineStr::default(),
                        InlineStr::default(),
                        InlineStr::default(),
                    ],
                },
            ))
            .id();

        app.update();

        let pbr_mat = mat_of(&app, pbr_e);
        assert!(pbr_mat.base.base_color_texture.is_some());
        assert!(pbr_mat.base.normal_map_texture.is_some());
        assert!(pbr_mat.base.metallic_roughness_texture.is_some());
        assert!(pbr_mat.base.emissive_texture.is_some());
        assert!(pbr_mat.extension.tex0.is_some());
        assert!(pbr_mat.extension.tex3.is_some());

        let custom_mat = mat_of(&app, custom_e);
        assert!(custom_mat.base.base_color_texture.is_none());
        assert!(custom_mat.base.normal_map_texture.is_none());
        assert!(custom_mat.extension.frag_shader.is_some());
        assert!(custom_mat.extension.tex0.is_some());
    }

    #[test]
    fn surface_material_key_sensitive_to_every_field_and_nan_neg_zero() {
        let base_surface = SurfaceParams {
            base_color: [0.25, 0.5, 0.75, 1.0],
            emissive: [0.1, 0.2, 0.3, 0.4],
            metallic: 0.2,
            roughness: 0.8,
            unlit: 0,
            alpha_mode: 0,
            cull_mode: 0,
            _pad: 0,
            shader_defs: 1,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        };
        let base_uniforms = ShaderUniforms {
            params: [[1.0, 2.0, 3.0, 4.0]; 8],
        };
        let base_assets = SurfaceAssets {
            vert_shader: InlineStr::from_str_trunc("v.wesl"),
            frag_shader: InlineStr::from_str_trunc("f.wesl"),
            tex_paths: [
                InlineStr::from_str_trunc("t0.png"),
                InlineStr::from_str_trunc("t1.png"),
                InlineStr::from_str_trunc("t2.png"),
                InlineStr::from_str_trunc("t3.png"),
            ],
        };

        let baseline = SurfaceMaterialKey::from_components(
            &base_surface,
            Some(&base_uniforms),
            Some(&base_assets),
        );

        for i in 0..4 {
            let mut s = base_surface;
            s.base_color[i] += 0.01;
            assert_ne!(
                SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
                baseline
            );

            let mut s = base_surface;
            s.emissive[i] += 0.01;
            assert_ne!(
                SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
                baseline
            );
        }

        for i in 0..2 {
            let mut s = base_surface;
            s.uv_scale[i] += 0.5;
            assert_ne!(
                SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
                baseline
            );

            let mut s = base_surface;
            s.uv_offset[i] += 0.25;
            assert_ne!(
                SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
                baseline
            );
        }

        let mut s_pad = base_surface;
        s_pad._pad = 99;
        let key_pad =
            SurfaceMaterialKey::from_components(&s_pad, Some(&base_uniforms), Some(&base_assets));
        assert_eq!(key_pad, baseline);
        assert_eq!(hash_key(&key_pad), hash_key(&baseline));

        // Canonical NaN & -0.0 normalization
        let nan1 = f32::from_bits(0x7FC0_0001);
        let nan2 = f32::from_bits(0xFFC0_ABCD);
        let k_a = SurfaceMaterialKey::from_components(
            &SurfaceParams {
                base_color: [-0.0; 4],
                metallic: nan1,
                uv_offset: [-0.0, nan1],
                ..Default::default()
            },
            Some(&ShaderUniforms {
                params: [[-0.0; 4]; 8],
            }),
            None,
        );
        let k_b = SurfaceMaterialKey::from_components(
            &SurfaceParams {
                base_color: [0.0; 4],
                metallic: nan2,
                uv_offset: [0.0, nan2],
                ..Default::default()
            },
            Some(&ShaderUniforms::default()),
            None,
        );
        assert_eq!(k_a, k_b);
        assert_eq!(hash_key(&k_a), hash_key(&k_b));
    }

    #[test]
    fn sync_surface_materials_missing_resource_and_partial_components() {
        let mut no_assets_app = App::new();
        no_assets_app.add_plugins(KalpaSyncPlugin);
        let e_noop = no_assets_app
            .world_mut()
            .spawn(SurfaceParams::default())
            .id();
        no_assets_app.update();
        assert!(
            no_assets_app
                .world()
                .get::<MeshMaterial3d<AbstractMaterial>>(e_noop)
                .is_none()
        );

        let mut app = headless_sync_app();
        let e_uniforms_only = app
            .world_mut()
            .spawn(ShaderUniforms {
                params: [[3.0, 4.0, 5.0, 6.0]; 8],
            })
            .id();
        let e_assets_only = app
            .world_mut()
            .spawn(SurfaceAssets {
                frag_shader: InlineStr::from_str_trunc("shaders/custom.wesl"),
                ..Default::default()
            })
            .id();
        app.update();

        let m_u = mat_of(&app, e_uniforms_only);
        assert_eq!(m_u.base.base_color, Color::linear_rgba(1.0, 1.0, 1.0, 1.0));
        assert_eq!(m_u.extension.params[0], Vec4::new(3.0, 4.0, 5.0, 6.0));

        let m_a = mat_of(&app, e_assets_only);
        assert_eq!(m_a.base.base_color, Color::linear_rgba(1.0, 1.0, 1.0, 1.0));
        assert_eq!(m_a.extension.params[0], Vec4::ZERO);
    }

    #[test]
    fn sync_surface_materials_uniform_cow_fork_recovery_and_cold_reload_gate() {
        let mut app = headless_sync_app();

        let e1 = app
            .world_mut()
            .spawn((
                SurfaceParams::default(),
                ShaderUniforms::default(),
                SurfaceAssets::default(),
            ))
            .id();
        let e2 = app
            .world_mut()
            .spawn((
                SurfaceParams::default(),
                ShaderUniforms::default(),
                SurfaceAssets::default(),
            ))
            .id();
        app.update();

        let h1_shared = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 handle")
            .0
            .id();
        let h2_shared = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e2)
            .expect("e2 handle")
            .0
            .id();
        assert_eq!(h1_shared, h2_shared);

        app.world_mut()
            .get_mut::<ShaderUniforms>(e1)
            .expect("e1 uniforms")
            .params[0] = [9.0, 8.0, 7.0, 6.0];
        app.update();

        let h1_owned = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 forked")
            .0
            .id();
        assert_ne!(h1_owned, h2_shared);
        assert!(app.world().get::<OwnedMaterialHandle>(e1).is_some());

        {
            let mut mats = app.world_mut().resource_mut::<Assets<AbstractMaterial>>();
            let mut mat = mats.get_mut(h1_owned).expect("owned mat");
            mat.extension.frag_shader = Some(Handle::<Shader>::default());
            mat.extension.tex0 = Some(Handle::<Image>::default());
        }

        app.world_mut()
            .get_mut::<SurfaceParams>(e1)
            .expect("e1 surface")
            .roughness = 0.25;
        app.update();

        {
            let mat = mat_of(&app, e1);
            assert!((mat.base.perceptual_roughness - 0.25).abs() < 1e-6);
            assert!(mat.extension.frag_shader.is_some());
            assert!(mat.extension.tex0.is_some());
        }

        app.world_mut()
            .get_mut::<SurfaceAssets>(e1)
            .expect("e1 assets")
            .frag_shader = InlineStr::from_str_trunc("shaders/reloaded.wesl");
        app.update();
        {
            let mat = mat_of(&app, e1);
            assert!(mat.extension.frag_shader.is_none());
            assert!(mat.extension.tex0.is_none());
        }

        app.world_mut()
            .resource_mut::<Assets<AbstractMaterial>>()
            .remove(h1_owned);
        app.world_mut()
            .get_mut::<SurfaceParams>(e1)
            .expect("e1 surface")
            .metallic = 0.9;
        app.update();

        let h1_recovered = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 recovered")
            .0
            .id();
        assert_ne!(h1_recovered, h1_owned);
        assert!(app.world().get::<OwnedMaterialHandle>(e1).is_some());
        assert!((mat_of(&app, e1).base.metallic - 0.9).abs() < 1e-6);
        assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);
    }

    #[test]
    fn sync_meshes_handles_all_primitives_and_missing_store() {
        let mut no_meshes_app = App::new();
        no_meshes_app.add_plugins(KalpaSyncPlugin);
        let e_noop = no_meshes_app.world_mut().spawn(MeshSource::default()).id();
        no_meshes_app.update();
        assert!(no_meshes_app.world().get::<Mesh3d>(e_noop).is_none());

        let mut app = headless_sync_app();
        let e_unknown = app
            .world_mut()
            .spawn(MeshSource {
                kind: 99,
                ..Default::default()
            })
            .id();
        let e_mut = app
            .world_mut()
            .spawn(MeshSource {
                kind: 0,
                dims: [1.0, 2.0, 3.0, 0.0],
                ..Default::default()
            })
            .id();
        let e_capsule = app
            .world_mut()
            .spawn(MeshSource {
                kind: 5,
                dims: [0.5, 1.5, 0.0, 0.0],
                ..Default::default()
            })
            .id();
        let e_rect = app
            .world_mut()
            .spawn(MeshSource {
                kind: 6,
                dims: [4.0, 2.0, 0.0, 0.0],
                ..Default::default()
            })
            .id();
        app.update();

        assert!(app.world().get::<Mesh3d>(e_unknown).is_none());
        assert!(app.world().get::<Mesh3d>(e_capsule).is_some());
        assert!(app.world().get::<Mesh3d>(e_rect).is_some());

        let old_mesh_id = app
            .world()
            .get::<Mesh3d>(e_mut)
            .expect("initial mesh")
            .0
            .id();
        app.world_mut()
            .get_mut::<MeshSource>(e_mut)
            .expect("src")
            .kind = 1;
        app.update();
        let new_mesh_id = app
            .world()
            .get::<Mesh3d>(e_mut)
            .expect("replaced mesh")
            .0
            .id();
        assert_ne!(old_mesh_id, new_mesh_id);
    }

    #[test]
    fn sync_lights_mutates_all_kinds_and_spot_angles() {
        let mut app = headless_sync_app();

        let e_point = app.world_mut().spawn(LightParams::default()).id();
        let e_dir = app
            .world_mut()
            .spawn(LightParams {
                kind: 1,
                ..Default::default()
            })
            .id();
        let e_spot = app
            .world_mut()
            .spawn(LightParams {
                kind: 2,
                inner_angle: 0.15,
                outer_angle: 0.55,
                ..Default::default()
            })
            .id();
        let e_unknown = app
            .world_mut()
            .spawn(LightParams {
                kind: 77,
                ..Default::default()
            })
            .id();
        app.update();

        assert!(app.world().get::<PointLight>(e_unknown).is_none());
        assert!(app.world().get::<DirectionalLight>(e_unknown).is_none());
        assert!(app.world().get::<SpotLight>(e_unknown).is_none());

        let sl = app.world().get::<SpotLight>(e_spot).expect("sl");
        assert!((sl.inner_angle - 0.15).abs() < 1e-6);
        assert!((sl.outer_angle - 0.55).abs() < 1e-6);

        app.world_mut()
            .get_mut::<LightParams>(e_point)
            .expect("point")
            .intensity = 4200.0;
        app.world_mut()
            .get_mut::<LightParams>(e_dir)
            .expect("dir")
            .shadows_enabled = 0;
        app.update();

        assert!(
            (app.world()
                .get::<PointLight>(e_point)
                .expect("pl")
                .intensity
                - 4200.0)
                .abs()
                < 1e-6
        );
        assert!(
            !app.world()
                .get::<DirectionalLight>(e_dir)
                .expect("dl")
                .shadow_maps_enabled
        );
    }

    #[test]
    fn sync_lights_removes_inactive_light_components_on_kind_switch() {
        let mut app = headless_sync_app();

        let e = app
            .world_mut()
            .spawn(LightParams {
                kind: 0, // Point
                ..Default::default()
            })
            .id();
        app.update();
        assert!(app.world().get::<PointLight>(e).is_some());
        assert!(app.world().get::<DirectionalLight>(e).is_none());
        assert!(app.world().get::<SpotLight>(e).is_none());

        // Switch Point -> Directional: PointLight must be removed.
        app.world_mut().get_mut::<LightParams>(e).expect("lp").kind = 1;
        app.update();
        assert!(app.world().get::<PointLight>(e).is_none());
        assert!(app.world().get::<DirectionalLight>(e).is_some());
        assert!(app.world().get::<SpotLight>(e).is_none());

        // Switch Directional -> Spot: DirectionalLight must be removed.
        app.world_mut().get_mut::<LightParams>(e).expect("lp").kind = 2;
        app.update();
        assert!(app.world().get::<PointLight>(e).is_none());
        assert!(app.world().get::<DirectionalLight>(e).is_none());
        assert!(app.world().get::<SpotLight>(e).is_some());

        // Switch Spot -> Point: SpotLight must be removed.
        app.world_mut().get_mut::<LightParams>(e).expect("lp").kind = 0;
        app.update();
        assert!(app.world().get::<PointLight>(e).is_some());
        assert!(app.world().get::<DirectionalLight>(e).is_none());
        assert!(app.world().get::<SpotLight>(e).is_none());
    }

    #[test]
    fn sync_cameras_handles_order_ortho_and_inplace_updates() {
        let mut app = headless_sync_app();

        let e_pre = app
            .world_mut()
            .spawn((
                Camera::default(),
                CameraParams {
                    clear_color: [0.1, 0.2, 0.3, 1.0],
                    fov_deg: 55.0,
                    near: 0.5,
                    far: 500.0,
                    active: 0,
                    order: 7,
                    ..Default::default()
                },
            ))
            .id();

        let e_ortho = app
            .world_mut()
            .spawn(CameraParams {
                projection_mode: 1,
                ortho_scale: 3.0,
                ..Default::default()
            })
            .id();

        app.update();

        let cam_pre = app.world().get::<Camera>(e_pre).expect("pre cam");
        assert_eq!(cam_pre.order, 7);
        assert!(!cam_pre.is_active);
        assert!(matches!(
            cam_pre.clear_color,
            ClearColorConfig::Custom(c) if c == Color::linear_rgba(0.1, 0.2, 0.3, 1.0)
        ));
        assert!(app.world().get::<Camera3d>(e_pre).is_some());
        assert!(matches!(
            app.world().get::<Projection>(e_ortho),
            Some(Projection::Orthographic(o)) if (o.scale - 3.0).abs() < 1e-6
        ));
    }
}

#[cfg(feature = "bevy_post_process")]
#[test]
fn sync_post_process_bloom_tonemapping_and_fog() {
    use bevy_app::prelude::*;
    use bevy_core_pipeline::tonemapping::Tonemapping;
    #[cfg(feature = "bevy_pbr")]
    use bevy_pbr::{DistanceFog, FogFalloff};
    use bevy_post_process::bloom::Bloom;
    use kalpa_sync::{KalpaSyncPlugin, PostProcessParams};

    let mut app = App::new();
    app.add_plugins(KalpaSyncPlugin);

    let e = app
        .world_mut()
        .spawn(PostProcessParams {
            bloom_enabled: 1,
            bloom_intensity: 0.42,
            bloom_threshold: 1.5,
            tonemapping: 5, // AgX
            fog_mode: 1,    // Linear
            fog_start: 12.0,
            fog_end: 80.0,
            ..Default::default()
        })
        .id();
    app.update();

    let bloom = app.world().get::<Bloom>(e).expect("bloom");
    assert!((bloom.intensity - 0.42).abs() < 1e-6);
    assert!((bloom.prefilter.threshold - 1.5).abs() < 1e-6);
    assert_eq!(app.world().get::<Tonemapping>(e), Some(&Tonemapping::AgX));
    #[cfg(feature = "bevy_pbr")]
    {
        let fog = app.world().get::<DistanceFog>(e).expect("fog");
        assert!(matches!(
            fog.falloff,
            FogFalloff::Linear { start, end } if (start - 12.0).abs() < 1e-6 && (end - 80.0).abs() < 1e-6
        ));
    }

    // Disable bloom and fog
    {
        let mut pp = app.world_mut().get_mut::<PostProcessParams>(e).expect("pp");
        pp.bloom_enabled = 0;
        pp.fog_mode = 0;
    }
    app.update();
    assert!(app.world().get::<Bloom>(e).is_none());
    #[cfg(feature = "bevy_pbr")]
    assert!(app.world().get::<DistanceFog>(e).is_none());
}

#[cfg(feature = "bevy_gltf")]
#[test]
fn sync_scenes_attaches_world_asset_root() {
    use bevy_app::prelude::*;
    use bevy_asset::{AssetApp, AssetPlugin};
    use bevy_world_serialization::{WorldAsset, WorldAssetRoot};
    use kalpa_abi::InlineStr;
    use kalpa_sync::{KalpaSyncPlugin, SceneSource};

    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()));
    app.init_asset::<WorldAsset>();
    app.add_plugins(KalpaSyncPlugin);

    let e = app
        .world_mut()
        .spawn(SceneSource {
            scene_index: 1,
            path: InlineStr::from_str_trunc("models/robot.glb"),
        })
        .id();
    app.update();

    assert!(app.world().get::<WorldAssetRoot>(e).is_some());
}

#[cfg(feature = "bevy_animation")]
#[test]
fn sync_animations_attaches_player_and_transitions() {
    use bevy_animation::{
        AnimationPlayer, graph::AnimationGraph, transition::AnimationTransitions,
    };
    use bevy_app::prelude::*;
    use bevy_asset::Assets;
    use kalpa_sync::{AnimPlayback, KalpaSyncPlugin};

    let mut app = App::new();
    app.insert_resource(Assets::<AnimationGraph>::default());
    app.add_plugins(KalpaSyncPlugin);

    let e = app
        .world_mut()
        .spawn(AnimPlayback {
            clip_index: 0,
            speed: 1.5,
            playing: 1,
            repeat: 1,
            ..Default::default()
        })
        .id();
    app.update();

    assert!(app.world().get::<AnimationPlayer>(e).is_some());
    assert!(app.world().get::<AnimationTransitions>(e).is_some());
}

#[cfg(feature = "bevy_animation")]
#[test]
fn sync_animations_handles_non_finite_and_huge_transition_secs() {
    use bevy_animation::{
        AnimationPlayer, graph::AnimationGraph, transition::AnimationTransitions,
    };
    use bevy_app::prelude::*;
    use bevy_asset::Assets;
    use kalpa_sync::{AnimPlayback, KalpaSyncPlugin};

    let mut app = App::new();
    app.insert_resource(Assets::<AnimationGraph>::default());
    app.add_plugins(KalpaSyncPlugin);

    let cases = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e25, -3.5];
    let entities: Vec<_> = cases
        .iter()
        .map(|&secs| {
            app.world_mut()
                .spawn(AnimPlayback {
                    transition_secs: secs,
                    ..Default::default()
                })
                .id()
        })
        .collect();
    app.update();

    for e in entities {
        assert!(app.world().get::<AnimationPlayer>(e).is_some());
        assert!(app.world().get::<AnimationTransitions>(e).is_some());
    }
}

#[cfg(feature = "bevy_sprite")]
#[test]
fn sync_sprites_and_atlas_layout_cache() {
    use bevy_app::prelude::*;
    use bevy_asset::Assets;
    use bevy_color::Color;
    use bevy_image::TextureAtlasLayout;
    use bevy_sprite::{Sprite, SpriteAlphaMode};
    use kalpa_abi::InlineStr;
    use kalpa_sync::{AtlasLayoutCache, KalpaSyncPlugin, SpriteAssets, SpriteParams};

    let mut app = App::new();
    app.insert_resource(Assets::<TextureAtlasLayout>::default());
    app.add_plugins(KalpaSyncPlugin);

    let e1 = app
        .world_mut()
        .spawn((
            SpriteParams {
                color: [1.0, 0.5, 0.25, 1.0],
                atlas_index: 2,
                flip_x: 1,
                alpha_mode: 0,
                ..Default::default()
            },
            SpriteAssets {
                path: InlineStr::default(),
                atlas_cols: 4,
                atlas_rows: 2,
                tile_size: [32, 32],
            },
        ))
        .id();
    let e2 = app
        .world_mut()
        .spawn((
            SpriteParams::default(),
            SpriteAssets {
                path: InlineStr::default(),
                atlas_cols: 4,
                atlas_rows: 2,
                tile_size: [32, 32],
            },
        ))
        .id();
    app.update();

    let s1 = app.world().get::<Sprite>(e1).expect("sprite 1");
    let s2 = app.world().get::<Sprite>(e2).expect("sprite 2");
    assert_eq!(s1.color, Color::linear_rgba(1.0, 0.5, 0.25, 1.0));
    assert!(s1.flip_x);
    assert_eq!(s1.alpha_mode, SpriteAlphaMode::Opaque);
    assert_eq!(app.world().resource::<AtlasLayoutCache>().len(), 1);
    assert_eq!(
        s1.texture_atlas.as_ref().expect("atlas1").layout.id(),
        s2.texture_atlas.as_ref().expect("atlas2").layout.id()
    );
    assert_eq!(s1.texture_atlas.as_ref().expect("atlas1").index, 2);
}

#[cfg(feature = "bevy_sprite")]
#[test]
fn sprite_atlas_key_rejects_overflow_and_oversized_grids() {
    use bevy_app::prelude::*;
    use bevy_asset::Assets;
    use bevy_image::TextureAtlasLayout;
    use bevy_sprite::Sprite;
    use kalpa_abi::InlineStr;
    use kalpa_sync::{AtlasLayoutKey, KalpaSyncPlugin, SpriteAssets, SpriteParams};

    // Overflowing pixel extents (would panic in TextureAtlasLayout::from_grid).
    let overflow_x = SpriteAssets {
        path: InlineStr::default(),
        atlas_cols: 2,
        atlas_rows: 1,
        tile_size: [u32::MAX, 1],
    };
    let overflow_y = SpriteAssets {
        path: InlineStr::default(),
        atlas_cols: 1,
        atlas_rows: 2,
        tile_size: [1, u32::MAX],
    };
    // Oversized grid (> 65_536 tiles; u16::MAX * u16::MAX would OOM).
    let huge_oom = SpriteAssets {
        path: InlineStr::default(),
        atlas_cols: u16::MAX,
        atlas_rows: u16::MAX,
        tile_size: [16, 16],
    };
    let just_over_cap = SpriteAssets {
        path: InlineStr::default(),
        atlas_cols: 256,
        atlas_rows: 257,
        tile_size: [16, 16],
    };
    let at_cap = SpriteAssets {
        path: InlineStr::default(),
        atlas_cols: 256,
        atlas_rows: 256,
        tile_size: [16, 16],
    };

    assert!(AtlasLayoutKey::from_sprite_assets(&overflow_x).is_none());
    assert!(AtlasLayoutKey::from_sprite_assets(&overflow_y).is_none());
    assert!(AtlasLayoutKey::from_sprite_assets(&huge_oom).is_none());
    assert!(AtlasLayoutKey::from_sprite_assets(&just_over_cap).is_none());
    assert!(AtlasLayoutKey::from_sprite_assets(&at_cap).is_some());

    let mut app = App::new();
    app.insert_resource(Assets::<TextureAtlasLayout>::default());
    app.add_plugins(KalpaSyncPlugin);

    let e_overflow = app
        .world_mut()
        .spawn((SpriteParams::default(), overflow_x))
        .id();
    let e_huge = app
        .world_mut()
        .spawn((SpriteParams::default(), huge_oom))
        .id();
    app.update();

    assert!(
        app.world()
            .get::<Sprite>(e_overflow)
            .expect("overflow sprite")
            .texture_atlas
            .is_none()
    );
    assert!(
        app.world()
            .get::<Sprite>(e_huge)
            .expect("huge sprite")
            .texture_atlas
            .is_none()
    );
}

#[cfg(feature = "bevy_text")]
#[test]
fn sync_world_text_attaches_text2d_and_billboard() {
    use bevy_app::prelude::*;
    use bevy_camera::Camera;
    use bevy_color::Color;
    use bevy_math::Quat;
    use bevy_sprite::Text2d;
    use bevy_text::{FontSize, TextColor, TextFont};
    use bevy_transform::components::{GlobalTransform, Transform};
    use kalpa_abi::InlineStr;
    use kalpa_sync::{KalpaSyncPlugin, WorldText};

    let mut app = App::new();
    app.add_plugins(KalpaSyncPlugin);

    let cam_rot = Quat::from_rotation_y(0.75);
    app.world_mut().spawn((
        Camera::default(),
        GlobalTransform::from(Transform::from_rotation(cam_rot)),
    ));

    let e = app
        .world_mut()
        .spawn((
            WorldText {
                text: InlineStr::from_str_trunc("Hello Kalpa"),
                color: [0.2, 0.8, 1.0, 1.0],
                font_size: 36.0,
                billboard: 1,
                _pad: [0; 3],
            },
            Transform::default(),
        ))
        .id();
    app.update();

    assert_eq!(
        app.world().get::<Text2d>(e).map(|t| t.0.as_str()),
        Some("Hello Kalpa")
    );
    assert_eq!(
        app.world().get::<TextColor>(e).map(|c| c.0),
        Some(Color::linear_rgba(0.2, 0.8, 1.0, 1.0))
    );
    assert_eq!(
        app.world().get::<TextFont>(e).map(|f| f.font_size),
        Some(FontSize::Px(36.0))
    );
    let xform = app.world().get::<Transform>(e).expect("transform");
    assert!(
        xform.rotation.abs_diff_eq(cam_rot, 1e-4),
        "xform.rotation={:?} cam_rot={:?}",
        xform.rotation,
        cam_rot
    );
}

#[cfg(feature = "bevy_text")]
#[test]
fn sync_text_billboards_handles_zero_scale_camera_and_avoids_redundant_mutations() {
    use bevy_app::prelude::*;
    use bevy_camera::Camera;
    use bevy_ecs::prelude::*;
    use bevy_math::{Quat, Vec3};
    use bevy_transform::TransformPlugin;
    use bevy_transform::components::{GlobalTransform, Transform};
    use kalpa_sync::{KalpaSyncPlugin, WorldText};

    // 1. Zero-scale / singular camera GlobalTransform must not panic and falls back to IDENTITY.
    let mut singular_app = App::new();
    singular_app.add_plugins(KalpaSyncPlugin);
    singular_app.world_mut().spawn((
        Camera::default(),
        GlobalTransform::from(Transform::from_scale(Vec3::ZERO)),
    ));
    let singular_text = singular_app
        .world_mut()
        .spawn((
            WorldText {
                billboard: 1,
                ..Default::default()
            },
            Transform::from_rotation(Quat::from_rotation_x(0.5)),
        ))
        .id();
    singular_app.update();
    assert_eq!(
        singular_app
            .world()
            .get::<Transform>(singular_text)
            .expect("singular text tf")
            .rotation,
        Quat::IDENTITY
    );

    // 2. Ordered before TransformSystems::Propagate so GlobalTransform reflects billboard rotation
    //    on the same frame, and subsequent frames with unchanged camera rotation do not dirty Transform.
    let mut app = App::new();
    app.add_plugins((TransformPlugin, KalpaSyncPlugin));

    // Register the change-tracking system before stepping so its `last_run` tick advances cleanly.
    #[derive(Resource, Default)]
    struct ChangedCount(usize);
    app.init_resource::<ChangedCount>();
    app.add_systems(
        Last,
        |mut count: ResMut<ChangedCount>, q: Query<Ref<Transform>, With<WorldText>>| {
            for tf in &q {
                if tf.is_changed() {
                    count.0 += 1;
                }
            }
        },
    );

    let cam_rot = Quat::from_rotation_y(0.9);
    app.world_mut()
        .spawn((Camera::default(), Transform::from_rotation(cam_rot)));
    let text_e = app
        .world_mut()
        .spawn((
            WorldText {
                billboard: 1,
                ..Default::default()
            },
            Transform::default(),
        ))
        .id();

    // First update propagates camera Transform -> GlobalTransform; second aligns billboard before Propagate.
    app.update();
    app.update();

    let propagated_rot = app
        .world()
        .get::<GlobalTransform>(text_e)
        .expect("billboard global")
        .to_scale_rotation_translation()
        .1;
    assert!(propagated_rot.abs_diff_eq(cam_rot, 1e-4));

    // Third update with unchanged camera rotation must NOT mark billboard Transform changed.
    app.world_mut().resource_mut::<ChangedCount>().0 = 0;
    app.update();
    assert_eq!(app.world().resource::<ChangedCount>().0, 0);
}

#[cfg(feature = "bevy_audio")]
#[test]
fn sync_audio_emitter_and_play_sound_message() {
    use bevy_app::prelude::*;
    use bevy_asset::{AssetApp, AssetPlugin};
    use bevy_audio::{AudioPlayer, AudioSource, PlaybackMode, PlaybackSettings};
    use kalpa_abi::InlineStr;
    use kalpa_sync::{AudioAsset, AudioEmitter, KalpaSyncPlugin, PlaySound};

    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()));
    app.init_asset::<AudioSource>();
    app.add_plugins(KalpaSyncPlugin);

    let emitter_e = app
        .world_mut()
        .spawn((
            AudioEmitter {
                volume: 0.5,
                speed: 1.25,
                playing: 1,
                looping: 1,
                spatial: 1,
                muted: 0,
                _pad: 0,
            },
            AudioAsset {
                path: InlineStr::from_str_trunc("audio/theme.ogg"),
            },
        ))
        .id();

    app.world_mut().write_message(PlaySound {
        path: InlineStr::from_str_trunc("audio/boom.wav"),
        volume: 0.8,
        speed: 1.0,
        spatial: 0,
        _pad: [0; 3],
    });
    app.update();

    assert!(app.world().get::<AudioPlayer>(emitter_e).is_some());
    let settings = app
        .world()
        .get::<PlaybackSettings>(emitter_e)
        .expect("settings");
    assert!(matches!(settings.mode, PlaybackMode::Loop));
    assert!(settings.spatial);

    // One-shot PlaySound entity spawned with PlaybackMode::Despawn
    let mut one_shots = app.world_mut().query::<(&AudioPlayer, &PlaybackSettings)>();
    let spawned: Vec<_> = one_shots
        .iter(app.world())
        .filter(|(_, s)| matches!(s.mode, PlaybackMode::Despawn))
        .collect();
    assert_eq!(spawned.len(), 1);

    // Changing AudioAsset path updates AudioPlayer handle; clearing path removes AudioPlayer.
    let first_handle = app
        .world()
        .get::<AudioPlayer>(emitter_e)
        .expect("initial player")
        .0
        .id();
    app.world_mut()
        .get_mut::<AudioAsset>(emitter_e)
        .expect("asset")
        .path = InlineStr::from_str_trunc("audio/battle.ogg");
    app.update();
    let second_handle = app
        .world()
        .get::<AudioPlayer>(emitter_e)
        .expect("updated player")
        .0
        .id();
    assert_ne!(first_handle, second_handle);

    app.world_mut()
        .get_mut::<AudioAsset>(emitter_e)
        .expect("asset")
        .path = InlineStr::default();
    app.update();
    assert!(app.world().get::<AudioPlayer>(emitter_e).is_none());
}

#[cfg(feature = "bevy_picking")]
#[test]
fn sync_picking_tags_and_forwards_pointer_events() {
    use bevy_app::prelude::*;
    use bevy_camera::NormalizedRenderTarget;
    use bevy_math::{Vec2, Vec3};
    use bevy_picking::Pickable;
    use bevy_picking::backend::HitData;
    use bevy_picking::events::{Pointer, PointerClick, PointerOver, PointerPress};
    use bevy_picking::pointer::{Location, PointerButton, PointerId};
    use kalpa_sync::{KalpaPickable, KalpaPointerEvent, KalpaSyncPlugin, PendingPointerEvents};

    let mut app = App::new();
    app.add_plugins(KalpaSyncPlugin);

    let e = app.world_mut().spawn(KalpaPickable).id();
    let cam_e = app.world_mut().spawn_empty().id();
    app.update();

    assert!(app.world().get::<Pickable>(e).is_some());

    let ptr = Pointer::new(
        PointerId::Mouse,
        Location {
            target: NormalizedRenderTarget::None {
                width: 800,
                height: 600,
            },
            position: Vec2::new(120.0, 240.0),
        },
    );
    let hit = HitData::new(cam_e, 5.0, Some(Vec3::new(1.0, 2.0, 3.0)), None);

    app.world_mut().trigger(PointerPress {
        entity: e,
        pointer: ptr.clone(),
        button: PointerButton::Primary,
        hit: hit.clone(),
        count: 1,
    });
    app.world_mut().trigger(PointerClick {
        entity: e,
        pointer: ptr.clone(),
        button: PointerButton::Secondary,
        hit: hit.clone(),
        duration: core::time::Duration::from_millis(50),
        count: 2,
    });
    app.world_mut().trigger(PointerOver {
        entity: e,
        pointer: ptr,
        hit,
    });

    let pending = app.world().resource::<PendingPointerEvents>();
    assert_eq!(pending.events.len(), 3);
    assert_eq!(pending.events[0].event_name, "pointer_press");
    assert_eq!(pending.events[0].target, e);
    assert_eq!(pending.events[0].payload.button, 0);
    assert_eq!(pending.events[1].event_name, "pointer_click");
    assert_eq!(pending.events[1].payload.button, 1);
    assert_eq!(pending.events[1].payload.count, 2);
    assert_eq!(pending.events[2].event_name, "pointer_over");
    assert_eq!(pending.events[2].payload.button, u8::MAX);
    assert_eq!(pending.events[2].payload.world_pos, [1.0, 2.0, 3.0]);

    let msgs = app
        .world()
        .resource::<bevy_ecs::message::Messages<KalpaPointerEvent>>();
    assert_eq!(msgs.len(), 3);

    // Standalone KalpaSyncPlugin clears PendingPointerEvents in `Last` so it never leaks unboundedly.
    app.update();
    assert!(
        app.world()
            .resource::<PendingPointerEvents>()
            .events
            .is_empty()
    );
}

#[cfg(feature = "bevy_camera_controller")]
#[test]
fn sync_camera_controllers_flycam_and_pan_orbit() {
    use bevy_app::prelude::*;
    use bevy_camera_controller::free_camera::FreeCamera;
    use bevy_camera_controller::pan_orbit_camera::prelude::PanOrbitCamera;
    use kalpa_sync::{FlyCamParams, KalpaSyncPlugin, PanOrbitParams};

    let mut app = App::new();
    app.add_plugins(KalpaSyncPlugin);

    let fly_e = app
        .world_mut()
        .spawn(FlyCamParams {
            sensitivity: 0.45,
            walk_speed: 12.0,
            ..Default::default()
        })
        .id();
    let orbit_e = app
        .world_mut()
        .spawn(PanOrbitParams {
            zoom_sensitivity: 2.0,
            allow_pan: 0,
            ..Default::default()
        })
        .id();
    app.update();

    let fc = app.world().get::<FreeCamera>(fly_e).expect("free cam");
    assert!((fc.sensitivity - 0.45).abs() < 1e-6);
    assert!((fc.walk_speed - 12.0).abs() < 1e-6);

    let poc = app
        .world()
        .get::<PanOrbitCamera>(orbit_e)
        .expect("pan orbit");
    assert!((poc.sensitivity.zoom - 2.0).abs() < 1e-6);
    assert!(!poc.enabled_motion.pan);
    assert!(poc.enabled_motion.orbit);

    // Disable FlyCamParams removes FreeCamera
    app.world_mut()
        .get_mut::<FlyCamParams>(fly_e)
        .expect("fly")
        .enabled = 0;
    app.update();
    assert!(app.world().get::<FreeCamera>(fly_e).is_none());
}

#[cfg(feature = "bevy_camera_controller")]
#[test]
fn sync_pan_orbit_clamps_non_finite_zoom_and_huge_smoothing() {
    use core::time::Duration;

    use bevy_app::prelude::*;
    use bevy_camera_controller::pan_orbit_camera::prelude::PanOrbitCamera;
    use kalpa_sync::{KalpaSyncPlugin, PanOrbitParams};

    let mut app = App::new();
    app.add_plugins(KalpaSyncPlugin);

    let e_zero_inf = app
        .world_mut()
        .spawn(PanOrbitParams {
            min_zoom: 0.0,
            max_zoom: 0.0,
            smoothing_ms: f32::INFINITY,
            ..Default::default()
        })
        .id();
    let e_neg_nan_huge = app
        .world_mut()
        .spawn(PanOrbitParams {
            min_zoom: -5.0,
            max_zoom: f32::NAN,
            smoothing_ms: 1e25,
            ..Default::default()
        })
        .id();
    let e_nan_all = app
        .world_mut()
        .spawn(PanOrbitParams {
            min_zoom: f32::NAN,
            max_zoom: -1.0,
            smoothing_ms: f32::NAN,
            ..Default::default()
        })
        .id();

    app.update();

    let poc0 = app.world().get::<PanOrbitCamera>(e_zero_inf).expect("poc0");
    assert!(poc0.zoom_limits.min_size_per_pixel.is_finite());
    assert!(poc0.zoom_limits.max_size_per_pixel.is_finite());
    assert!(poc0.zoom_limits.min_size_per_pixel >= 1e-9 - 1e-15);
    assert!(poc0.zoom_limits.min_size_per_pixel <= poc0.zoom_limits.max_size_per_pixel);
    assert_eq!(poc0.smoothing.orbit, Duration::ZERO);
    assert_eq!(poc0.smoothing.pan, Duration::ZERO);
    assert_eq!(poc0.smoothing.zoom, Duration::ZERO);

    let poc1 = app
        .world()
        .get::<PanOrbitCamera>(e_neg_nan_huge)
        .expect("poc1");
    assert!(poc1.zoom_limits.min_size_per_pixel.is_finite());
    assert!(poc1.zoom_limits.max_size_per_pixel.is_finite());
    assert!(poc1.zoom_limits.min_size_per_pixel <= poc1.zoom_limits.max_size_per_pixel);
    assert!(poc1.smoothing.orbit <= Duration::from_secs(60));
    assert!(poc1.smoothing.zoom <= Duration::from_secs(120));

    let poc2 = app.world().get::<PanOrbitCamera>(e_nan_all).expect("poc2");
    assert!(poc2.zoom_limits.min_size_per_pixel.is_finite());
    assert!(poc2.zoom_limits.max_size_per_pixel.is_finite());
    assert!(poc2.zoom_limits.min_size_per_pixel <= poc2.zoom_limits.max_size_per_pixel);
    assert_eq!(poc2.smoothing.orbit, Duration::ZERO);
    assert_eq!(poc2.smoothing.pan, Duration::ZERO);
    assert_eq!(poc2.smoothing.zoom, Duration::ZERO);
}
