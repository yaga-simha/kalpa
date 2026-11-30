//! Subsystem integration coverage tests for `kalpa_runtime` (`KalpaInspectorExt`,
//! `LogRingBuffer`/`KalpaLogLayer`, `DynamicStates`/`KalpaDespawnOnExit`, `ScheduleControl`/
//! `SimTransport`/`OncePre`/`OncePost`, `TrustMode::Signed`, and `.kratu` asset DAG cascades).
#![forbid(unsafe_code)]

mod common;

use std::mem::{offset_of, size_of};
use std::sync::Arc;

use bevy::prelude::{Changed, Entity, GlobalTransform, QueryState, Transform, Vec3};
use kalpa_abi::{
    HandleId, KalpaResult, LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR, LOG_LEVEL_INFO, LOG_LEVEL_TRACE,
    LOG_LEVEL_WARN,
};
use kalpa_runtime::{
    DynamicStates, KalpaDespawnOnExit, KalpaInspectorExt, KalpaLogLayer, KalpaRegistryRevision,
    LogEntry, LogRingBuffer, ModLifecycleFlush, ScheduleControl, SurfaceParams,
    kalpa_state_transition_system,
};
use tracing_subscriber::prelude::*;

use common::TestApp;

#[cfg(feature = "kratu-jit")]
use {
    bevy::asset::{AssetEvent, AssetServer, Assets},
    common::{TempAssetDir, assert_approx_f32},
    kalpa_runtime::{
        DEFAULT_MOD_HEAP_LIMIT, KalpaModuleAsset, KalpaWorldExt, KratuAssetRegistry,
        KratuAssetStatus, OncePhase, SimTransport,
    },
    std::sync::atomic::Ordering,
};

/// Verifies `KalpaInspectorExt` metadata (`KalpaTypeMeta`, `KalpaFieldMeta`,
/// `KalpaRegistryRevision`), live POD byte reads/writes on built-in & Kratu components/resources,
/// bounds/kind/unknown-handle error rejections, and `Changed<T>` mutation tick bumping.
#[test]
fn inspector_ext_metadata_live_rw_errors_and_tick_bumping() {
    let mut app = TestApp::minimal();
    let initial_rev = app.world().resource::<KalpaRegistryRevision>().0;

    // Built-in metadata check.
    let types = app.world().kalpa_types();
    let tf_meta = types
        .iter()
        .find(|t| t.name == "Transform")
        .expect("Transform meta");
    assert!(!tf_meta.is_resource);
    assert!(!tf_meta.is_tag);
    assert_eq!(tf_meta.size, size_of::<Transform>());
    let gt_meta = types
        .iter()
        .find(|t| t.name == "GlobalTransform")
        .expect("GlobalTransform meta");
    let surf_meta = types
        .iter()
        .find(|t| t.name == "SurfaceParams")
        .expect("SurfaceParams meta");
    let ft_meta = types
        .iter()
        .find(|t| t.name == "FrameTime")
        .expect("FrameTime meta");
    assert!(ft_meta.is_resource);

    let tf_h = tf_meta.handle;
    let gt_h = gt_meta.handle;
    let surf_h = surf_meta.handle;
    let ft_h = ft_meta.handle;

    // Spawn an entity with Transform, GlobalTransform, and SurfaceParams.
    let entity = app
        .world_mut()
        .spawn((
            Transform::from_xyz(1.0, 2.0, 3.0),
            GlobalTransform::from_xyz(10.0, 20.0, 30.0),
            SurfaceParams::default(),
        ))
        .id();

    let mut handles = Vec::new();
    app.world().entity_kalpa_handles_into(entity, &mut handles);
    assert!(handles.windows(2).all(|w| w[0].0 < w[1].0));
    assert!(handles.contains(&tf_h));
    assert!(handles.contains(&gt_h));
    assert!(handles.contains(&surf_h));

    let mut arch_handles = Vec::new();
    let ent_ref = app.world().entity(entity);
    let arch = ent_ref.archetype();
    app.world()
        .kalpa_archetype_handles_into(arch, &mut arch_handles);
    assert_eq!(handles, arch_handles);

    // Clear initial Changed flags via one update.
    let mut changed_surf: QueryState<Entity, Changed<SurfaceParams>> =
        app.world_mut().query_filtered();
    app.update();
    assert_eq!(changed_surf.iter(app.world()).count(), 0);

    // Live POD read & write on SurfaceParams bumps Changed tick.
    let mut buf = Vec::new();
    let tick_before = app
        .world()
        .read_pod_component_into(entity, surf_h, &mut buf)
        .expect("read SurfaceParams");
    assert_eq!(buf.len(), size_of::<SurfaceParams>());
    let rough_off = offset_of!(SurfaceParams, roughness);
    buf[rough_off..rough_off + 4].copy_from_slice(&0.88_f32.to_le_bytes());
    let tick_after = app
        .world_mut()
        .write_pod_component(entity, surf_h, &buf)
        .expect("write SurfaceParams");
    assert!(tick_after >= tick_before);
    assert_eq!(changed_surf.iter(app.world()).count(), 1);
    assert!(
        (app.world()
            .get::<SurfaceParams>(entity)
            .expect("SurfaceParams")
            .roughness
            - 0.88)
            .abs()
            < 1e-6
    );

    // Live POD read & write on Transform and read-only GlobalTransform.
    assert!(
        app.world()
            .read_pod_component_into(entity, tf_h, &mut buf)
            .is_some()
    );
    let tr_off = offset_of!(Transform, translation);
    buf[tr_off..tr_off + 4].copy_from_slice(&9.0_f32.to_le_bytes());
    app.world_mut()
        .write_pod_component(entity, tf_h, &buf)
        .expect("write Transform");
    assert_eq!(
        app.world()
            .get::<Transform>(entity)
            .expect("tf")
            .translation,
        Vec3::new(9.0, 2.0, 3.0)
    );

    assert!(
        app.world()
            .read_pod_component_into(entity, gt_h, &mut buf)
            .is_some()
    );
    assert_eq!(buf.len(), 64);

    // Error rejections: unknown handle, invalid handle, wrong kind, wrong byte length, read-only.
    assert!(
        app.world()
            .read_pod_component_into(entity, HandleId(999_999), &mut buf)
            .is_none()
    );
    assert_eq!(
        app.world_mut()
            .write_pod_component(entity, HandleId::INVALID, &[]),
        Err(KalpaResult::ERR_NOT_FOUND)
    );
    assert_eq!(
        app.world_mut()
            .write_pod_component(entity, ft_h, &[0u8; 24]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut()
            .write_pod_component(entity, gt_h, &[0u8; 64]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut()
            .write_pod_component(entity, surf_h, &[0u8; 4]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert!(!app.world().read_pod_resource_into(tf_h, &mut buf));
    assert_eq!(
        app.world_mut().write_pod_resource(tf_h, &[0u8; 48]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut().write_pod_resource(ft_h, &[0u8; 3]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );

    // Live resource read on read-only FrameTime succeeds while write is rejected.
    assert!(app.world().read_pod_resource_into(ft_h, &mut buf));
    assert_eq!(buf.len(), size_of::<kalpa_runtime::FrameTime>());
    assert_eq!(
        app.world_mut().write_pod_resource(ft_h, &buf),
        Err(KalpaResult::ERR_INVALID_ARG)
    );

    // Live resource read/write round-trip on writable AmbientParams.
    let amb_h = app
        .world()
        .kalpa_types()
        .iter()
        .find(|t| t.name == "AmbientParams")
        .expect("AmbientParams")
        .handle;
    assert!(app.world().read_pod_resource_into(amb_h, &mut buf));
    assert_eq!(buf.len(), size_of::<kalpa_runtime::AmbientParams>());
    buf[16..20].copy_from_slice(&420.0_f32.to_le_bytes());
    app.world_mut()
        .write_pod_resource(amb_h, &buf)
        .expect("write AmbientParams");
    assert!(
        (app.world()
            .resource::<kalpa_runtime::AmbientParams>()
            .brightness
            - 420.0)
            .abs()
            < 1e-6
    );

    #[cfg(feature = "kratu-jit")]
    {
        let src = r#"
module cov::inspector;
extern component EntityName;
enum Mode { Idle, Active }
tag MarkerTag;
component Stats {
    mode: Mode = Mode::Idle,
    hp: f32 = 42.0,
}
resource GlobalTuning {
    gravity: f32 = 9.81,
    steps: u32 = 4,
}
sys init {
    spawn {
        EntityName("inspected"),
        MarkerTag,
        Stats { mode: Mode::Active, hp: 99.0 },
    };
}
schedule Startup { init }
"#;
        let mod_id = app
            .world_mut()
            .reload_kratu_source(src, "cov_inspector.kratu", DEFAULT_MOD_HEAP_LIMIT)
            .expect("load cov::inspector");
        let after_load_rev = app.world().resource::<KalpaRegistryRevision>().0;
        assert!(after_load_rev > initial_rev);

        let inspected = app.expect_entity("inspected");
        let types = app.world().kalpa_types();
        let tag_meta = types
            .iter()
            .find(|t| t.name == "MarkerTag")
            .expect("MarkerTag");
        assert!(tag_meta.is_tag);
        assert_eq!(tag_meta.size, 0);

        let stats_meta = types.iter().find(|t| t.name == "Stats").expect("Stats");
        assert!(!stats_meta.is_resource);
        assert_eq!(stats_meta.fields.len(), 2);
        assert_eq!(
            stats_meta.fields[0].enum_variants,
            vec!["Idle".to_owned(), "Active".to_owned()]
        );
        assert_eq!(stats_meta.fields[1].name, "hp");

        let tuning_meta = types
            .iter()
            .find(|t| t.name == "GlobalTuning")
            .expect("GlobalTuning");
        assert!(tuning_meta.is_resource);
        assert_eq!(tuning_meta.default_bytes.len(), 8);

        let stats_h = stats_meta.handle;
        let hp_off = stats_meta.fields[1].offset as usize;
        let tuning_h = tuning_meta.handle;
        let tag_h = tag_meta.handle;

        // Read/write dynamic component & zero-sized tag & resource.
        assert!(
            app.world()
                .read_pod_component_into(inspected, tag_h, &mut buf)
                .is_some()
        );
        assert!(buf.is_empty());
        app.world_mut()
            .write_pod_component(inspected, tag_h, &[])
            .expect("write tag");

        assert!(
            app.world()
                .read_pod_component_into(inspected, stats_h, &mut buf)
                .is_some()
        );
        assert_approx_f32(
            f32::from_le_bytes(buf[hp_off..hp_off + 4].try_into().expect("4 bytes")),
            99.0,
            "Stats.hp read",
        );
        buf[hp_off..hp_off + 4].copy_from_slice(&123.5_f32.to_le_bytes());
        app.world_mut()
            .write_pod_component(inspected, stats_h, &buf)
            .expect("write Stats");
        assert!(
            app.world()
                .read_pod_component_into(inspected, stats_h, &mut buf)
                .is_some()
        );
        assert_approx_f32(
            f32::from_le_bytes(buf[hp_off..hp_off + 4].try_into().expect("4 bytes")),
            123.5,
            "Stats.hp updated",
        );

        assert!(app.world().read_pod_resource_into(tuning_h, &mut buf));
        assert_approx_f32(
            f32::from_le_bytes(buf[0..4].try_into().expect("4 bytes")),
            9.81,
            "GlobalTuning.gravity",
        );
        buf[0..4].copy_from_slice(&3.71_f32.to_le_bytes());
        app.world_mut()
            .write_pod_resource(tuning_h, &buf)
            .expect("write GlobalTuning");
        assert!(app.world().read_pod_resource_into(tuning_h, &mut buf));
        assert_approx_f32(
            f32::from_le_bytes(buf[0..4].try_into().expect("4 bytes")),
            3.71,
            "GlobalTuning.gravity updated",
        );

        app.world_mut().unload_mod(mod_id).expect("unload");
        app.run_flush();
        assert!(app.world().resource::<KalpaRegistryRevision>().0 > after_load_rev);
    }
    #[cfg(not(feature = "kratu-jit"))]
    let _ = initial_rev;
}

/// Verifies `LogRingBuffer` capacity wrap-around, `KalpaLogLayer::drain_into`, level filtering,
/// and multi-threaded concurrent pushes.
#[test]
fn logging_ring_buffer_wraparound_drain_filter_and_concurrent() {
    let mut ring = LogRingBuffer::default();
    for i in 0..700u32 {
        ring.push(LogEntry {
            level: LOG_LEVEL_INFO,
            target: "cov".to_owned(),
            message: format!("entry_{i}"),
        });
    }
    assert_eq!(ring.len(), LogRingBuffer::DEFAULT_CAPACITY);
    assert_eq!(ring.entries().front().expect("oldest").message, "entry_188");
    assert_eq!(ring.entries().back().expect("newest").message, "entry_699");

    // Level-filtered subscriber + drain_into snapshot.
    let layer = KalpaLogLayer::default();
    let sub = tracing_subscriber::registry().with(
        layer
            .clone()
            .with_filter(tracing_subscriber::filter::LevelFilter::WARN),
    );
    tracing::subscriber::with_default(sub, || {
        tracing::trace!("ignored_trace");
        tracing::debug!("ignored_debug");
        tracing::info!("ignored_info");
        tracing::warn!(target: "cov::warn", code = 7u32, "warn_msg");
        tracing::error!(target: "cov::err", "err_msg");
    });

    let mut dst = LogRingBuffer::default();
    layer.drain_into(&mut dst);
    assert_eq!(dst.len(), 2);
    assert_eq!(dst.entries()[0].level, LOG_LEVEL_WARN);
    assert_eq!(dst.entries()[0].message, "warn_msg code=7");
    assert_eq!(dst.entries()[1].level, LOG_LEVEL_ERROR);
    assert_eq!(dst.entries()[1].message, "err_msg");
    assert!(layer.shared_buffer().lock().is_empty());

    // All 5 log levels + 4-thread concurrent emission.
    let conc_layer = KalpaLogLayer::default();
    let conc_sub = Arc::new(tracing_subscriber::registry().with(conc_layer.clone()));
    tracing::subscriber::with_default(Arc::clone(&conc_sub), || {
        tracing::trace!("t");
        tracing::debug!("d");
        tracing::info!("i");
        tracing::warn!("w");
        tracing::error!("e");
    });
    let mut levels = LogRingBuffer::default();
    conc_layer.drain_into(&mut levels);
    let got_levels: Vec<u32> = levels.entries().iter().map(|e| e.level).collect();
    assert_eq!(
        got_levels,
        vec![
            LOG_LEVEL_TRACE,
            LOG_LEVEL_DEBUG,
            LOG_LEVEL_INFO,
            LOG_LEVEL_WARN,
            LOG_LEVEL_ERROR,
        ]
    );

    std::thread::scope(|s| {
        for tid in 0..4u32 {
            let sub = Arc::clone(&conc_sub);
            s.spawn(move || {
                tracing::subscriber::with_default(sub, || {
                    for n in 0..160u32 {
                        tracing::info!(target: "cov::mt", "worker_{tid}_{n}");
                    }
                });
            });
        }
    });
    let mut mt_dst = LogRingBuffer::default();
    conc_layer.drain_into(&mut mt_dst);
    assert_eq!(mt_dst.len(), LogRingBuffer::DEFAULT_CAPACITY);
    assert!(mt_dst.entries().iter().all(|e| e.target == "cov::mt"));
}

/// Verifies `DynamicStates` register, non-forced vs forced transitions, `SubState` derivation,
/// and `KalpaDespawnOnExit` multi-state cleanup.
#[test]
fn dynamic_states_register_force_substate_and_multi_despawn() {
    let mut app = TestApp::minimal();
    let root = HandleId(100);
    let sub_a = HandleId(101);
    let sub_b = HandleId(102);

    {
        let mut st = app.world_mut().resource_mut::<DynamicStates>();
        st.register_state(root, None, 2, 0);
        st.register_state(sub_a, Some((root, 1)), 2, 0);
        st.register_state(sub_b, Some((sub_a, 1)), 2, 0);
        st.set_state_metadata(root, "AppPhase", vec!["Menu".into(), "Play".into()]);
    }
    kalpa_state_transition_system(app.world_mut());
    assert!(app.world().resource::<DynamicStates>().is_in_state(root, 0));
    assert_eq!(
        app.world()
            .resource::<DynamicStates>()
            .current_variant(sub_a),
        None
    );

    // Non-forced same-variant transition does not despawn KalpaDespawnOnExit(root, 0).
    let menu_marker = app
        .world_mut()
        .spawn(KalpaDespawnOnExit {
            state: root,
            variant: 0,
        })
        .id();
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(root, 0, false);
    kalpa_state_transition_system(app.world_mut());
    assert!(app.world().get_entity(menu_marker).is_ok());

    // Forced same-variant transition triggers exit + re-enter, despawning `menu_marker`.
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(root, 0, true);
    kalpa_state_transition_system(app.world_mut());
    assert!(app.world().get_entity(menu_marker).is_err());

    // Enter root::1 -> sub_a::0, then sub_a::1 -> sub_b::0.
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(root, 1, false);
    kalpa_state_transition_system(app.world_mut());
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(sub_a, 1, false);
    kalpa_state_transition_system(app.world_mut());
    assert!(
        app.world()
            .resource::<DynamicStates>()
            .is_in_state(sub_b, 0)
    );

    let e_root = app
        .world_mut()
        .spawn(KalpaDespawnOnExit {
            state: root,
            variant: 1,
        })
        .id();
    let e_sub_a = app
        .world_mut()
        .spawn(KalpaDespawnOnExit {
            state: sub_a,
            variant: 1,
        })
        .id();
    let e_sub_b = app
        .world_mut()
        .spawn(KalpaDespawnOnExit {
            state: sub_b,
            variant: 0,
        })
        .id();
    let e_keep = app
        .world_mut()
        .spawn(KalpaDespawnOnExit {
            state: root,
            variant: 0,
        })
        .id();

    // Exiting root::1 cascades deactivation through sub_a and sub_b, despawning all 3.
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(root, 0, false);
    kalpa_state_transition_system(app.world_mut());
    assert!(app.world().get_entity(e_root).is_err());
    assert!(app.world().get_entity(e_sub_a).is_err());
    assert!(app.world().get_entity(e_sub_b).is_err());
    assert!(app.world().get_entity(e_keep).is_ok());

    let infos = app.world().list_dynamic_states();
    assert_eq!(infos.len(), 3);
    assert_eq!(infos[0].name, "AppPhase");
    assert_eq!(infos[1].parent, Some((root, 1)));
}

/// Verifies `ScheduleControl` system pause/resume/reorder, `SimTransport` pause/step/resume, and
/// `OncePre`/`OncePost` ordering & fault handling.
#[test]
fn lifecycle_schedule_control_sim_transport_and_once_ordering() {
    let mut app = TestApp::minimal();

    // Verify `ScheduleControl::pending_reorder` resets at `ModLifecycleFlush`.
    app.world_mut()
        .resource_mut::<ScheduleControl>()
        .pending_reorder = true;
    app.world_mut().run_schedule(ModLifecycleFlush);
    assert!(!app.world().resource::<ScheduleControl>().pending_reorder);

    #[cfg(feature = "kratu-jit")]
    {
        let src = r#"
module cov::lifecycle;
extern component Transform, EntityName;

sys init {
    spawn {
        EntityName("lc_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys fixed_step {
    query(tf: &mut Transform).named("lc_box").update(|c| {
        c.tf.translation.x += 1.0;
    });
}

sys update_step {
    query(tf: &mut Transform).named("lc_box").update(|c| {
        c.tf.translation.y += 1.0;
    });
}

sys pre_once {
    query(tf: &mut Transform).named("lc_box").update(|c| {
        c.tf.translation.z += 10.0;
    });
}

sys post_once {
    query(tf: &mut Transform).named("lc_box").update(|c| {
        c.tf.translation.z *= 2.0;
    });
}

schedule Startup { init }
schedule FixedUpdate {
    once(pre) pre_once,
    fixed_step,
    once(post) post_once,
}
schedule Update { update_step }
"#;
        let mod_id = app
            .world_mut()
            .reload_kratu_source(src, "cov_lifecycle.kratu", DEFAULT_MOD_HEAP_LIMIT)
            .expect("load cov::lifecycle");

        // Verify `list_once_systems` reports both Pre and Post entries.
        let once_list = app.world().list_once_systems();
        assert_eq!(once_list.len(), 2);
        assert!(
            once_list
                .iter()
                .any(|o| o.name == "pre_once" && o.phase == OncePhase::Pre)
        );
        assert!(
            once_list
                .iter()
                .any(|o| o.name == "post_once" && o.phase == OncePhase::Post)
        );

        app.update(); // Startup spawns lc_box; Update increments y -> 1.0.
        app.run_fixed(); // Pre (+10 -> 10) -> Dyn (x += 1 -> 1) -> Post (*2 -> 20).
        let box_e = app.expect_entity("lc_box");
        let p1 = app.translation(box_e);
        assert_approx_f32(p1.x, 1.0, "x after first fixed");
        assert_approx_f32(p1.y, 1.0, "y after first update");
        assert_approx_f32(p1.z, 20.0, "z proves Pre (+10) ran before Post (*2)");

        // Pause SimTransport -> FixedUpdate skips dynamic set while Update still ticks.
        app.world_mut().resource_mut::<SimTransport>().paused = true;
        app.update();
        app.run_fixed();
        let p2 = app.translation(box_e);
        assert_approx_f32(p2.x, 1.0, "paused FixedUpdate must not advance x");
        assert_approx_f32(p2.y, 2.0, "Update still advances while SimTransport paused");

        // Single-step -> advances exactly one FixedUpdate frame then re-pauses in Last.
        app.world_mut().resource_mut::<SimTransport>().step_once = true;
        app.run_fixed();
        app.update();
        assert!(!app.world().resource::<SimTransport>().step_once);
        app.run_fixed();
        assert_approx_f32(app.translation(box_e).x, 2.0, "single-step advanced once");

        // Unpause SimTransport, then disable `fixed_step` via `ScheduleControl`.
        app.world_mut().resource_mut::<SimTransport>().paused = false;
        {
            let sc = app.world().resource::<ScheduleControl>();
            let fixed_entry = sc
                .entries
                .iter()
                .find(|e| e.mod_id == mod_id && e.name == "fixed_step")
                .expect("ScheduleControl entry");
            fixed_entry.enabled.store(false, Ordering::Relaxed);
        }
        app.run_fixed();
        assert_approx_f32(app.translation(box_e).x, 2.0, "disabled system skipped");

        {
            let sc = app.world().resource::<ScheduleControl>();
            let fixed_entry = sc
                .entries
                .iter()
                .find(|e| e.mod_id == mod_id && e.name == "fixed_step")
                .expect("ScheduleControl entry");
            fixed_entry.enabled.store(true, Ordering::Relaxed);
        }
        app.run_fixed();
        assert_approx_f32(app.translation(box_e).x, 3.0, "re-enabled system runs");

        // Unloading a module with pending `Once` entries purges `OnceQueues` cleanly before drain,
        // and a failing `assert!` inside a `once` system logs cleanly without crashing the host.
        let pending_once_src = r#"
module cov::once_unload;
extern component Transform, EntityName;

sys init {
    spawn {
        EntityName("unload_once_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys pending_post {
    query(tf: &mut Transform).named("unload_once_box").update(|c| {
        c.tf.translation.x += 99.0;
    });
}

schedule Startup { init }
schedule FixedUpdate { once(post) pending_post }
"#;
        let pending_id = app
            .world_mut()
            .reload_kratu_source(
                pending_once_src,
                "cov_once_unload.kratu",
                DEFAULT_MOD_HEAP_LIMIT,
            )
            .expect("load pending_once_src");
        app.update();
        let unload_box = app.expect_entity("unload_once_box");
        app.world_mut().unload_mod(pending_id).expect("unload");
        app.run_flush();
        app.run_fixed();
        assert_approx_f32(
            app.translation(unload_box).x,
            0.0,
            "pending once(post) must be purged on unload+flush",
        );

        let soft_assert_src = r#"
module cov::once_assert;
extern component Transform, EntityName;

sys init {
    spawn {
        EntityName("assert_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys check_and_mark {
    assert!(false, "non-crashing once check");
    query(tf: &mut Transform).named("assert_box").update(|c| {
        c.tf.translation.x += 7.0;
    });
}

schedule Startup { init }
schedule FixedUpdate { once(pre) check_and_mark }
"#;
        app.world_mut()
            .reload_kratu_source(
                soft_assert_src,
                "cov_once_assert.kratu",
                DEFAULT_MOD_HEAP_LIMIT,
            )
            .expect("load soft_assert_src");
        app.update();
        app.run_fixed();
        let assert_box = app.expect_entity("assert_box");
        assert_approx_f32(
            app.translation(assert_box).x,
            7.0,
            "once(pre) assert! failure logs without crashing host",
        );
    }
}

/// Verifies additional Ed25519 envelope, tamper, malformed hex/magic, and key-mismatch edge cases.
#[cfg(feature = "signed-mods")]
#[test]
fn trust_additional_envelope_tamper_and_key_mismatch_edge_cases() {
    use ed25519_dalek::SigningKey;
    use kalpa_runtime::trust::{
        BINARY_SIG_ENVELOPE_MAGIC, KRATU_SIG_ENVELOPE_PREFIX, encode_hex_sig, sidecar_sig_path,
        sign_artifact_bytes, sign_binary_envelope, sign_kratu_envelope, split_binary_envelope,
        split_kratu_envelope, verify_binary_bundle, verify_kratu_source, verify_native_library,
    };
    use kalpa_runtime::{ModLoadError, TrustMode};

    let sk = SigningKey::from_bytes(&[0x11u8; 32]);
    let wrong_sk = SigningKey::from_bytes(&[0x22u8; 32]);
    let pk = sk.verifying_key().to_bytes();
    let mode = TrustMode::Signed(pk);

    // Inline `.kratu` CRLF header and whitespace tolerance.
    let raw = "module edge::crlf;\nsys noop {}\nschedule Update { noop }\n";
    let hex = encode_hex_sig(&sign_artifact_bytes(&sk, raw.as_bytes()));
    let crlf_envelope = format!(
        "{KRATU_SIG_ENVELOPE_PREFIX}  {}  \r\n{raw}",
        hex.to_uppercase()
    );
    assert!(split_kratu_envelope(&crlf_envelope).is_some());
    assert_eq!(
        verify_kratu_source(&mode, &crlf_envelope, None, None).expect("CRLF + uppercase hex"),
        raw
    );

    // Missing newline, short hex, non-hex char, empty payload.
    assert!(split_kratu_envelope(&format!("{KRATU_SIG_ENVELOPE_PREFIX}{hex}")).is_none());
    let short_hex = format!("{KRATU_SIG_ENVELOPE_PREFIX}{}\n{raw}", &hex[..126]);
    assert!(matches!(
        verify_kratu_source(&mode, &short_hex, None, None),
        Err(ModLoadError::InvalidSignature)
    ));
    let non_hex = format!("{KRATU_SIG_ENVELOPE_PREFIX}z{}\n{raw}", &hex[1..]);
    assert!(matches!(
        verify_kratu_source(&mode, &non_hex, None, None),
        Err(ModLoadError::InvalidSignature)
    ));

    let empty_signed = sign_kratu_envelope(&sk, "");
    assert_eq!(
        verify_kratu_source(&mode, &empty_signed, None, None).expect("empty signed kratu"),
        ""
    );

    // Binary envelope edge cases: truncated header, bad magic, empty payload, wrong key, bad pk.
    assert!(split_binary_envelope(&[0u8; 71]).is_none());
    let mut bad_magic = sign_binary_envelope(&sk, b"payload");
    bad_magic[7] = b'X';
    assert!(split_binary_envelope(&bad_magic).is_none());
    assert!(matches!(
        verify_binary_bundle(&mode, &bad_magic, None),
        Err(ModLoadError::InvalidSignature)
    ));

    let empty_bin = sign_binary_envelope(&sk, &[]);
    assert_eq!(empty_bin.len(), 72);
    assert!(empty_bin.starts_with(BINARY_SIG_ENVELOPE_MAGIC));
    assert_eq!(
        verify_binary_bundle(&mode, &empty_bin, None).expect("empty binary envelope"),
        &[] as &[u8]
    );

    let wrong_key_bin = sign_binary_envelope(&wrong_sk, b"data");
    assert!(matches!(
        verify_binary_bundle(&mode, &wrong_key_bin, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // Invalid verifying key bytes rejected cleanly.
    let bad_pk_mode = TrustMode::Signed([0xFFu8; 32]);
    assert!(matches!(
        verify_binary_bundle(&bad_pk_mode, &empty_bin, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // Detached signature length/tamper & disk sidecar fallback.
    let payload = b"artifact_payload";
    let mut raw_sig = sign_artifact_bytes(&sk, payload);
    assert!(matches!(
        verify_binary_bundle(&mode, payload, Some(&raw_sig[..63])),
        Err(ModLoadError::InvalidSignature)
    ));
    raw_sig[31] ^= 0x80;
    assert!(matches!(
        verify_binary_bundle(&mode, payload, Some(&raw_sig)),
        Err(ModLoadError::InvalidSignature)
    ));

    let tmp_dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("kalpa_trust_edge_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let script_path = tmp_dir.join("edge.kratu");
    std::fs::write(&script_path, raw).expect("write script");
    // Missing sidecar -> InvalidSignature.
    assert!(matches!(
        verify_kratu_source(&mode, raw, None, Some(&script_path)),
        Err(ModLoadError::InvalidSignature)
    ));
    // Valid uppercase hex sidecar -> Ok.
    std::fs::write(
        sidecar_sig_path(&script_path),
        format!("{}\n", hex.to_uppercase()),
    )
    .expect("write sig");
    assert_eq!(
        verify_kratu_source(&mode, raw, None, Some(&script_path)).expect("disk sidecar"),
        raw
    );

    // Native library missing file -> Library error; missing .sig -> InvalidSignature.
    assert!(matches!(
        verify_native_library(&mode, &tmp_dir.join("missing.dylib")),
        Err(ModLoadError::Library(_))
    ));
    let fake_lib = tmp_dir.join("fake.dylib");
    std::fs::write(&fake_lib, b"not_a_real_dylib").expect("write fake lib");
    assert!(matches!(
        verify_native_library(&mode, &fake_lib),
        Err(ModLoadError::InvalidSignature)
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// Verifies multi-file dependency DAG topological invalidation, syntax/sema LKG preservation &
/// recovery, asset removal, and hot-reload cycle safety.
#[cfg(feature = "kratu-jit")]
#[test]
fn assets_multi_file_dag_lkg_diagnostics_and_cycle_safety() {
    let tmp = TempAssetDir::new("cov_assets_dag");
    tmp.write(
        "base.kratu",
        r#"
module demo::base;
extern component Transform, EntityName;
sys init_base {
    spawn { EntityName("base_e"), Transform { translation: vec3(0.0, 0.0, 0.0) } };
}
sys step_base {
    query(tf: &mut Transform).named("base_e").update(|c| { c.tf.translation.x += 1.0; });
}
schedule Startup { init_base }
schedule FixedUpdate { step_base }
"#,
    );
    tmp.write(
        "left.kratu",
        r#"
module demo::left;
use demo::base;
extern component Transform, EntityName;
sys init_left {
    spawn { EntityName("left_e"), Transform { translation: vec3(0.0, 0.0, 0.0) } };
}
sys step_left {
    query(tf: &mut Transform).named("left_e").update(|c| { c.tf.translation.x += 2.0; });
}
schedule Startup { init_left }
schedule FixedUpdate { step_left }
"#,
    );
    tmp.write(
        "right.kratu",
        r#"
module demo::right;
use demo::base;
extern component Transform, EntityName;
sys step_right {
    query(tf: &mut Transform).named("base_e").update(|c| { c.tf.translation.y += 1.0; });
}
schedule FixedUpdate { step_right }
"#,
    );
    tmp.write(
        "top.kratu",
        r#"
module demo::top;
use demo::left;
use demo::right;
extern component Transform, EntityName;
sys init_top {
    spawn { EntityName("top_e"), Transform { translation: vec3(0.0, 0.0, 0.0) } };
}
sys step_top {
    query(tf: &mut Transform).named("top_e").update(|c| { c.tf.translation.x += 3.0; });
}
schedule Startup { init_top }
schedule FixedUpdate { step_top }
"#,
    );
    tmp.write(
        "isolated.kratu",
        r#"
module demo::isolated;
sys noop {}
schedule Update { noop }
"#,
    );

    let mut app = TestApp::with_asset_dir(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let top_h = server.load::<KalpaModuleAsset>("top.kratu");
    let iso_h = server.load::<KalpaModuleAsset>("isolated.kratu");

    for _ in 0..150 {
        app.update();
        if app.world().resource::<KratuAssetRegistry>().len() == 5 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 5);
    assert!(
        !app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    let iso_mod_id = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(iso_h.id())
        .expect("isolated mod_id");
    let base_h = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .iter()
        .find_map(|(id, a)| {
            (a.path == "base.kratu")
                .then(|| app.world().resource::<AssetServer>().get_id_handle(id))
        })
        .flatten()
        .expect("base handle");
    let left_h = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&top_h)
        .expect("top asset")
        .dependencies[0]
        .clone();

    app.run_fixed();
    let base_e = app.expect_entity("base_e");
    let left_e = app.expect_entity("left_e");
    let top_e = app.expect_entity("top_e");
    assert_approx_f32(app.translation(base_e).x, 1.0, "base initial");
    assert_approx_f32(app.translation(left_e).x, 2.0, "left initial");
    assert_approx_f32(app.translation(top_e).x, 3.0, "top initial");

    // Edit `base.kratu` -> cascades to `left`/`right`/`top` while `isolated` stays untouched.
    let base_v2 = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&base_h)
        .expect("base")
        .source
        .replace("+= 1.0", "+= 5.0");
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&base_h)
        .expect("base mut")
        .source = base_v2;
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: base_h.id() });
    app.update();
    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(iso_h.id()),
        Some(iso_mod_id)
    );
    app.run_fixed();
    assert_approx_f32(app.translation(base_e).x, 6.0, "base cascaded v2");

    // Syntax error in `left.kratu` -> preserves LKG and records diagnostics.
    let left_lkg = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&left_h)
        .expect("left")
        .source
        .clone();
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&left_h)
        .expect("left mut")
        .source = "module demo::left;\nsys broken { let x = ; }\n".to_owned();
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: left_h.id() });
    app.update();
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );
    let left_failed = app
        .world()
        .resource::<KratuAssetRegistry>()
        .statuses()
        .find_map(|(id, _, st)| (id == left_h.id()).then_some(st))
        .expect("left status");
    match left_failed {
        KratuAssetStatus::Failed {
            lkg_active,
            diagnostics,
        } => {
            assert!(*lkg_active);
            assert!(!diagnostics.is_empty());
            assert!(diagnostics[0].line.is_some());
        }
        KratuAssetStatus::Loaded { .. } => panic!("expected Failed status"),
    }
    app.run_fixed();
    assert_approx_f32(app.translation(left_e).x, 6.0, "left LKG still ticking");

    // Fix `left.kratu` first so `has_lkg_failure()` clears, then inject a sema error into
    // `top.kratu` -> LKG preserved; then recover `top.kratu`.
    let top_lkg = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&top_h)
        .expect("top")
        .source
        .clone();
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&left_h)
        .expect("left mut")
        .source = left_lkg;
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: left_h.id() });
    app.update();
    assert!(
        !app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&top_h)
        .expect("top mut")
        .source =
        "module demo::top;\nextern component GlobalTransform;\nsys bad { query(gt: &mut GlobalTransform).update(|c| {}); }\nschedule FixedUpdate { bad }\n".to_owned();
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: top_h.id() });
    app.update();
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&top_h)
        .expect("top mut")
        .source = top_lkg;
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: top_h.id() });
    app.update();
    assert!(
        !app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    // Removing `isolated.kratu` unloads its module.
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Removed { id: iso_h.id() });
    app.update();
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 4);
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(iso_h.id())
            .is_none()
    );

    // Hot-reload cycle safety: cyclic `cyc_a <-> cyc_b` dependencies terminate cleanly.
    let (ca_h, cb_h) = {
        let mut assets = app.world_mut().resource_mut::<Assets<KalpaModuleAsset>>();
        let ca_h = assets.add(KalpaModuleAsset {
            path: "cyc_a.kratu".to_owned(),
            source: "module demo::cyc_a;\nsys a_noop {}\nschedule Update { a_noop }\n".to_owned(),
            imports: vec!["demo::cyc_b".to_owned()],
            dependencies: Vec::new(),
        });
        let cb_h = assets.add(KalpaModuleAsset {
            path: "cyc_b.kratu".to_owned(),
            source: "module demo::cyc_b;\nsys b_noop {}\nschedule Update { b_noop }\n".to_owned(),
            imports: vec!["demo::cyc_a".to_owned()],
            dependencies: vec![ca_h.clone()],
        });
        assets
            .get_mut(&ca_h)
            .expect("ca mut")
            .dependencies
            .push(cb_h.clone());
        (ca_h, cb_h)
    };
    app.world_mut()
        .resource_mut::<bevy::ecs::message::Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Added { id: ca_h.id() });
    app.update();
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(ca_h.id())
            .is_some()
    );
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(cb_h.id())
            .is_some()
    );
}
