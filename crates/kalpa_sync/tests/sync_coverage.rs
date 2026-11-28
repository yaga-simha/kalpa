#![forbid(unsafe_code)]
//! Comprehensive integration tests for `kalpa_sync` POD components, key normalization, and sync systems.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use bevy::camera::{ClearColorConfig, Projection};
use bevy::material::AlphaMode;
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use bevy::shader::Shader;
use kalpa_abi::InlineStr;
use kalpa_sync::{
    AbstractMaterial, CameraParams, KalpaSyncPlugin, LightParams, MeshSource, OwnedMaterialHandle,
    ShaderUniforms, SurfaceAssets, SurfaceMaterialCache, SurfaceMaterialKey, SurfaceParams,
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
fn surface_params_alpha_cull_unlit_shader_defs_and_colors() {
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
}

#[test]
fn surface_material_key_sensitive_to_every_field_and_neg_zero() {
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

    // Mutate every SurfaceParams field individually.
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

    let mut s = base_surface;
    s.metallic += 0.01;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    let mut s = base_surface;
    s.roughness -= 0.01;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    let mut s = base_surface;
    s.unlit = 1;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    let mut s = base_surface;
    s.alpha_mode = 2;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    let mut s = base_surface;
    s.cull_mode = 2;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    let mut s = base_surface;
    s.shader_defs = 2;
    assert_ne!(
        SurfaceMaterialKey::from_components(&s, Some(&base_uniforms), Some(&base_assets)),
        baseline
    );

    // _pad must NOT affect SurfaceMaterialKey.
    let mut s_pad = base_surface;
    s_pad._pad = 99;
    let key_pad =
        SurfaceMaterialKey::from_components(&s_pad, Some(&base_uniforms), Some(&base_assets));
    assert_eq!(key_pad, baseline);
    assert_eq!(hash_key(&key_pad), hash_key(&baseline));

    // Uniforms Presence & Every Element.
    assert_ne!(
        SurfaceMaterialKey::from_components(&base_surface, None, Some(&base_assets)),
        baseline
    );
    for r in 0..8 {
        for c in 0..4 {
            let mut u = base_uniforms;
            u.params[r][c] += 0.5;
            assert_ne!(
                SurfaceMaterialKey::from_components(&base_surface, Some(&u), Some(&base_assets)),
                baseline
            );
        }
    }

    // Assets Presence & Every Path Slot.
    assert_ne!(
        SurfaceMaterialKey::from_components(&base_surface, Some(&base_uniforms), None),
        baseline
    );
    {
        let mut a = base_assets;
        a.vert_shader = InlineStr::from_str_trunc("v2.wesl");
        assert_ne!(
            SurfaceMaterialKey::from_components(&base_surface, Some(&base_uniforms), Some(&a)),
            baseline
        );
    }
    {
        let mut a = base_assets;
        a.frag_shader = InlineStr::from_str_trunc("f2.wesl");
        assert_ne!(
            SurfaceMaterialKey::from_components(&base_surface, Some(&base_uniforms), Some(&a)),
            baseline
        );
    }
    for t in 0..4 {
        let mut a = base_assets;
        a.tex_paths[t] = InlineStr::from_str_trunc("other.png");
        assert_ne!(
            SurfaceMaterialKey::from_components(&base_surface, Some(&base_uniforms), Some(&a)),
            baseline
        );
    }

    // -0.0 normalization across ALL float fields + Hash/Eq consistency.
    let neg_zero_surface = SurfaceParams {
        base_color: [-0.0; 4],
        emissive: [-0.0; 4],
        metallic: -0.0,
        roughness: -0.0,
        ..Default::default()
    };
    let pos_zero_surface = SurfaceParams {
        base_color: [0.0; 4],
        emissive: [0.0; 4],
        metallic: 0.0,
        roughness: 0.0,
        ..Default::default()
    };
    let neg_zero_uniforms = ShaderUniforms {
        params: [[-0.0; 4]; 8],
    };
    let pos_zero_uniforms = ShaderUniforms::default();

    let k_neg = SurfaceMaterialKey::from_components(
        &neg_zero_surface,
        Some(&neg_zero_uniforms),
        Some(&base_assets),
    );
    let k_pos = SurfaceMaterialKey::from_components(
        &pos_zero_surface,
        Some(&pos_zero_uniforms),
        Some(&base_assets),
    );
    assert_eq!(k_neg, k_pos);
    assert_eq!(hash_key(&k_neg), hash_key(&k_pos));
}

#[test]
fn sync_surface_materials_missing_resource_and_partial_components() {
    // Missing Assets<AbstractMaterial> must be a clean no-op.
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

    // Entity with only ShaderUniforms or only SurfaceAssets attaches default SurfaceParams material.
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
    assert_ne!(
        app.world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e_uniforms_only)
            .expect("u mat")
            .0
            .id(),
        app.world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e_assets_only)
            .expect("a mat")
            .0
            .id()
    );
}

#[test]
fn sync_surface_materials_uniform_cow_fork_recovery_and_cold_reload_gate() {
    let mut app = headless_sync_app();

    // 1. Two siblings with identical SurfaceParams + ShaderUniforms share one handle.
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

    // 2. COW fork triggered by ShaderUniforms mutation (SurfaceParams untouched).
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
    assert_eq!(
        mat_of(&app, e1).extension.params[0],
        Vec4::new(9.0, 8.0, 7.0, 6.0)
    );
    assert_eq!(mat_of(&app, e2).extension.params[0], Vec4::ZERO);

    // 3. Hot-only update (reload_assets == false) preserves injected cold handles,
    //    while Changed<SurfaceAssets> (reload_assets == true) re-evaluates them.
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
        assert!(
            mat.extension.frag_shader.is_some(),
            "hot-only update must not reload/clear cold shader handles"
        );
        assert!(
            mat.extension.tex0.is_some(),
            "hot-only update must not reload/clear cold texture handles"
        );
    }

    // Mutate SurfaceAssets -> triggers Changed<SurfaceAssets> -> reload_assets == true.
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

    // 4. Externally removed owned material recovers cleanly on next mutation.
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
fn sync_meshes_handles_missing_store_asset_kind_unknown_and_mutation() {
    let mut no_meshes_app = App::new();
    no_meshes_app.add_plugins(KalpaSyncPlugin);
    let e_noop = no_meshes_app.world_mut().spawn(MeshSource::default()).id();
    no_meshes_app.update();
    assert!(no_meshes_app.world().get::<Mesh3d>(e_noop).is_none());

    let mut app = headless_sync_app();
    let e_asset_empty = app
        .world_mut()
        .spawn(MeshSource {
            kind: 4,
            ..Default::default()
        })
        .id();
    let e_asset_path = app
        .world_mut()
        .spawn(MeshSource {
            kind: 4,
            path: InlineStr::from_str_trunc("meshes/box.glb"),
            ..Default::default()
        })
        .id();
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
    app.update();

    assert!(app.world().get::<Mesh3d>(e_asset_empty).is_none());
    assert!(app.world().get::<Mesh3d>(e_asset_path).is_none());
    assert!(app.world().get::<Mesh3d>(e_unknown).is_none());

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
    assert!(app.world().resource::<Assets<Mesh>>().contains(new_mesh_id));
}

#[test]
fn sync_lights_mutates_all_kinds_shadows_and_ignores_unknown() {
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

    // Mutate PointLight in-place + toggle shadows off.
    {
        let mut lp = app
            .world_mut()
            .get_mut::<LightParams>(e_point)
            .expect("point");
        lp.color = [1.0, 0.25, 0.0, 1.0];
        lp.intensity = 4200.0;
        lp.range = 42.0;
        lp.shadows_enabled = 0;
    }
    // Mutate DirectionalLight in-place + toggle shadows off.
    {
        let mut lp = app.world_mut().get_mut::<LightParams>(e_dir).expect("dir");
        lp.color = [0.8, 0.9, 1.0, 1.0];
        lp.intensity = 12_000.0;
        lp.shadows_enabled = 0;
    }
    // Mutate SpotLight in-place + toggle shadows off.
    {
        let mut lp = app
            .world_mut()
            .get_mut::<LightParams>(e_spot)
            .expect("spot");
        lp.color = [0.2, 1.0, 0.4, 1.0];
        lp.intensity = 3300.0;
        lp.range = 33.0;
        lp.shadows_enabled = 0;
    }
    app.update();

    let pl = app.world().get::<PointLight>(e_point).expect("pl");
    assert_eq!(pl.color, Color::linear_rgba(1.0, 0.25, 0.0, 1.0));
    assert!((pl.intensity - 4200.0).abs() < 1e-6);
    assert!((pl.range - 42.0).abs() < 1e-6);
    assert!(!pl.shadow_maps_enabled);

    let dl = app.world().get::<DirectionalLight>(e_dir).expect("dl");
    assert_eq!(dl.color, Color::linear_rgba(0.8, 0.9, 1.0, 1.0));
    assert!((dl.illuminance - 12_000.0).abs() < 1e-6);
    assert!(!dl.shadow_maps_enabled);

    let sl = app.world().get::<SpotLight>(e_spot).expect("sl");
    assert_eq!(sl.color, Color::linear_rgba(0.2, 1.0, 0.4, 1.0));
    assert!((sl.intensity - 3300.0).abs() < 1e-6);
    assert!((sl.range - 33.0).abs() < 1e-6);
    assert!(!sl.shadow_maps_enabled);

    // Toggle shadows back on.
    app.world_mut()
        .get_mut::<LightParams>(e_point)
        .expect("point")
        .shadows_enabled = 1;
    app.world_mut()
        .get_mut::<LightParams>(e_dir)
        .expect("dir")
        .shadows_enabled = 1;
    app.world_mut()
        .get_mut::<LightParams>(e_spot)
        .expect("spot")
        .shadows_enabled = 1;
    app.update();

    assert!(
        app.world()
            .get::<PointLight>(e_point)
            .expect("pl")
            .shadow_maps_enabled
    );
    assert!(
        app.world()
            .get::<DirectionalLight>(e_dir)
            .expect("dl")
            .shadow_maps_enabled
    );
    assert!(
        app.world()
            .get::<SpotLight>(e_spot)
            .expect("sl")
            .shadow_maps_enabled
    );
}

#[test]
fn sync_cameras_handles_preexisting_camera_missing_projection_and_inplace_updates() {
    let mut app = headless_sync_app();

    // 1. Pre-existing Camera without Camera3d preserves unrelated fields (order) while attaching Camera3d + Projection.
    let e_pre = app
        .world_mut()
        .spawn((
            Camera {
                order: 7,
                ..Default::default()
            },
            CameraParams {
                clear_color: [0.1, 0.2, 0.3, 1.0],
                fov_deg: 55.0,
                near: 0.5,
                far: 500.0,
                active: 0,
                ..Default::default()
            },
        ))
        .id();

    // 2. Camera3d + Camera without Projection gets Projection inserted.
    let e_no_proj = app
        .world_mut()
        .spawn((
            Camera3d::default(),
            Camera::default(),
            CameraParams {
                fov_deg: 75.0,
                near: 0.25,
                far: 250.0,
                ..Default::default()
            },
        ))
        .id();

    // 3. Camera3d only (missing both Camera and Projection) gets both inserted.
    let e_cam3d_only = app
        .world_mut()
        .spawn((Camera3d::default(), CameraParams::default()))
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
        app.world().get::<Projection>(e_pre),
        Some(Projection::Perspective(p))
            if (p.fov - 55.0_f32.to_radians()).abs() < 1e-5
                && (p.near - 0.5).abs() < 1e-6
                && (p.far - 500.0).abs() < 1e-6
    ));

    assert!(matches!(
        app.world().get::<Projection>(e_no_proj),
        Some(Projection::Perspective(p))
            if (p.fov - 75.0_f32.to_radians()).abs() < 1e-5
                && (p.near - 0.25).abs() < 1e-6
                && (p.far - 250.0).abs() < 1e-6
    ));
    assert!(app.world().get::<Camera>(e_cam3d_only).is_some());
    assert!(app.world().get::<Projection>(e_cam3d_only).is_some());

    // Update all fields in-place on e_pre.
    {
        let mut cp = app.world_mut().get_mut::<CameraParams>(e_pre).expect("cp");
        cp.clear_color = [0.9, 0.8, 0.7, 1.0];
        cp.near = 1.25;
        cp.far = 2500.0;
        cp.fov_deg = 90.0;
        cp.active = 1;
    }
    app.update();

    let cam_updated = app.world().get::<Camera>(e_pre).expect("updated cam");
    assert!(cam_updated.is_active);
    assert!(matches!(
        cam_updated.clear_color,
        ClearColorConfig::Custom(c) if c == Color::linear_rgba(0.9, 0.8, 0.7, 1.0)
    ));
    assert!(matches!(
        app.world().get::<Projection>(e_pre),
        Some(Projection::Perspective(p))
            if (p.fov - 90.0_f32.to_radians()).abs() < 1e-5
                && (p.near - 1.25).abs() < 1e-6
                && (p.far - 2500.0).abs() < 1e-6
    ));
}
