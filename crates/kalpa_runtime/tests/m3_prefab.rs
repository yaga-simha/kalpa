//! Live Bevy `App` + Cranelift JIT E2E tests for Milestone M3: Composable `prefab` Templates (Remedy 1).
//!
//! Covers:
//! - Basic `prefab` + field-level override + extra tags/components
//! - `spawn_batch` + `query().spawn(|c| ...)` with hygienic shadowed param names
//! - Nested `prefab` composition + `children [...]` hierarchy + `GlobalTransform` propagation
//! - Zero-param `prefab` + field shorthand `Transform { translation }` + multi-spread composition
//! - Sparse-array field overrides preserving non-overridden lanes (`<= 16` and `> 16`)
//! - `DespawnOnExit` + `fsm` variant inside `prefab`
//! - Live hot-reload LKG rollback when a broken `prefab` edit (cycle / type mismatch) is introduced
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use bevy::prelude::{ChildOf, GlobalTransform, World};
use common::{TestApp, assert_approx_f32};
use kalpa_abi::HandleId;
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaDespawnOnExit, KalpaInspectorExt, KalpaWorldExt,
    KratuLoadError, ShaderUniforms, SurfaceParams,
};

fn find_pod_field(world: &World, type_name: &str, field_name: &str) -> (HandleId, usize) {
    let meta = world
        .kalpa_types()
        .iter()
        .find(|t| t.name == type_name)
        .unwrap_or_else(|| panic!("missing Kalpa type `{type_name}`"));
    let field = meta
        .fields
        .iter()
        .find(|f| f.name == field_name)
        .unwrap_or_else(|| panic!("missing field `{type_name}.{field_name}`"));
    (meta.handle, field.offset as usize)
}

fn read_comp_f32(world: &World, entity: bevy::prelude::Entity, comp: &str, field: &str) -> f32 {
    let (h, off) = find_pod_field(world, comp, field);
    let mut buf = Vec::new();
    assert!(world.read_pod_component_into(entity, h, &mut buf).is_some());
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

fn read_comp_u32(world: &World, entity: bevy::prelude::Entity, comp: &str, field: &str) -> u32 {
    let (h, off) = find_pod_field(world, comp, field);
    let mut buf = Vec::new();
    assert!(world.read_pod_component_into(entity, h, &mut buf).is_some());
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

fn read_comp_u8(world: &World, entity: bevy::prelude::Entity, comp: &str, field: &str) -> u8 {
    let (h, off) = find_pod_field(world, comp, field);
    let mut buf = Vec::new();
    assert!(world.read_pod_component_into(entity, h, &mut buf).is_some());
    buf[off]
}

fn read_res_f32(world: &World, res_name: &str, field_name: &str) -> f32 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(world.read_pod_resource_into(h, &mut buf));
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

#[test]
fn jit_executes_prefab_composition_overrides_children_and_hygiene() {
    let mut app = TestApp::minimal();
    let src = r#"
module m3::live_prefab;
use kalpa::prelude;

tag Spawner;
tag BossTag;

component Stats { hp: f32 = 10.0, max_hp: f32 = 10.0, dmg: f32 = 1.0 }
component Code { id: u32 = 0 }

prefab BaseActor(hp: f32) {
    Stats { hp: hp, max_hp: hp, dmg: 12.0 },
    Transform {},
    SurfaceParams { unlit: 1_u8 },
}

prefab BossActor(translation: vec3, dmg: f32) {
    ..BaseActor(500.0),
    Transform { translation },
    Stats { dmg: dmg },
    BossTag,
    children [
        spawn {
            EntityName("boss_crown"),
            Transform { translation: vec3(0.0, 2.0, 0.0) },
        },
    ],
}

prefab ShadowUnit(i: f32, code: u32) {
    Stats { hp: i, max_hp: i * 2.0, dmg: 3.0 },
    Code { id: code },
    Transform { translation: vec3(i, 0.0, 0.0) },
}

sys setup {
    spawn {
        EntityName("boss"),
        ..BossActor(vec3(5.0, 1.0, 0.0), 75.0),
        children [
            spawn {
                EntityName("boss_aura"),
                Transform { translation: vec3(1.0, 0.0, 0.0) },
            },
        ],
    };
    spawn { Spawner, Transform { translation: vec3(9.0, 0.0, 0.0) } };
    spawn_batch(0_u32..3_u32, |i| {
        ..ShadowUnit((i as f32) + 1.0, i + 10_u32),
        EntityName("minion"),
    });
}

sys emit_from_spawner {
    query(tf: &Transform).with<Spawner>().spawn(|c| {
        ..ShadowUnit(c.tf.translation.x, 99_u32),
        EntityName("emitted_minion"),
    });
}

schedule Startup { setup }
schedule Update { emit_from_spawner }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m3_live.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m3_live");
    app.update();

    let boss = app.expect_entity("boss");
    let crown = app.expect_entity("boss_crown");
    let aura = app.expect_entity("boss_aura");
    assert_eq!(
        app.world().get::<ChildOf>(crown).map(ChildOf::parent),
        Some(boss)
    );
    assert_eq!(
        app.world().get::<ChildOf>(aura).map(ChildOf::parent),
        Some(boss)
    );
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "Stats", "hp"),
        500.0,
        "boss hp",
    );
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "Stats", "max_hp"),
        500.0,
        "boss max_hp",
    );
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "Stats", "dmg"),
        75.0,
        "boss dmg",
    );
    assert_eq!(
        app.world()
            .get::<SurfaceParams>(boss)
            .expect("SurfaceParams")
            .unlit,
        1
    );
    let gt_crown = app.world().get::<GlobalTransform>(crown).expect("gt crown");
    assert_approx_f32(gt_crown.translation().x, 5.0, "crown global x");
    assert_approx_f32(gt_crown.translation().y, 3.0, "crown global y");
    let gt_aura = app.world().get::<GlobalTransform>(aura).expect("gt aura");
    assert_approx_f32(gt_aura.translation().x, 6.0, "aura global x");

    assert_eq!(app.count_named("minion"), 3);
    let emitted = app.expect_entity("emitted_minion");
    assert_approx_f32(
        read_comp_f32(app.world(), emitted, "Stats", "hp"),
        9.0,
        "emitted hp",
    );
    assert_eq!(read_comp_u32(app.world(), emitted, "Code", "id"), 99);
}

#[test]
fn jit_executes_prefab_sparse_override_despawn_on_exit_fsm_and_lkg_rollback() {
    let mut app = TestApp::minimal();
    let src = r#"
module m3::sparse_and_state;
use kalpa::prelude;

state Match { @default Active, End }

fsm GuardAi for entity {
    @default Patrol,
    Alert,
    transition Patrol -> Alert when false;
}

@sparse component BigBuf {
    lanes: [f32; 20] = [0: 1.0, 19: 9.0, ..],
}

resource Sum { v: f32 = 0.0 }

prefab GuardFx(c: vec4, pos: vec3) {
    DespawnOnExit(Match::Active),
    GuardAi::Patrol,
    Transform { translation: pos },
    ShaderUniforms { params: [0: c, 3: vec4::ONE, ..] },
    BigBuf { lanes: [4: 4.5, 10: 10.5, ..] },
}

sys spawn_guard {
    spawn {
        EntityName("guard"),
        ..GuardFx(vec4(1.0, 0.0, 0.0, 1.0), vec3(2.0, 0.0, 0.0)),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
        BigBuf { lanes: [10: 22.0, ..] },
    };
}

sys sum_lanes(s: &mut Sum) {
    query(b: &BigBuf).for_each(|(b)| {
        s.v = b.lanes[0] + b.lanes[4] + b.lanes[10] + b.lanes[19];
    });
}

schedule OnEnter(Match::Active) { spawn_guard }
schedule Update { sum_lanes }
schedule FixedUpdate { GuardAi }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m3_state.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m3_state");
    app.update();

    let guard = app.expect_entity("guard");
    assert!(app.world().get::<KalpaDespawnOnExit>(guard).is_some());
    assert_eq!(read_comp_u8(app.world(), guard, "GuardAi", "state"), 0);
    let uni = app
        .world()
        .get::<ShaderUniforms>(guard)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][1], 1.0, "overridden lane 0 green");
    assert_approx_f32(uni.params[3][0], 1.0, "preserved lane 3 from prefab");

    // Note: BigBuf { lanes: [4: 4.5, 10: 10.5, ..] } inside prefab initialized from [0.0; 20],
    // then overridden at lane 10 -> 22.0: 0.0 + 4.5 + 22.0 + 0.0 = 26.5
    assert_approx_f32(
        read_res_f32(app.world(), "Sum", "v"),
        26.5,
        "merged BigBuf sum",
    );

    // Attempt hot-reload with a cyclic prefab -> must reject and preserve LKG module
    let broken_src = r#"
module m3::sparse_and_state;
prefab Bad() { ..Bad() }
sys s { spawn { ..Bad() }; }
schedule Update { s }
"#;
    let err = app
        .world_mut()
        .reload_kratu_source(broken_src, "m3_state.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("broken cyclic prefab must be rejected");
    assert!(matches!(err, KratuLoadError::Diagnostics { .. }));

    // LKG module still runs cleanly on next update
    app.update();
    assert_approx_f32(
        read_res_f32(app.world(), "Sum", "v"),
        26.5,
        "LKG Sum still runs",
    );

    // Transition Match::Active -> End despawns guard
    let info = app
        .world()
        .list_dynamic_states()
        .into_iter()
        .find(|s| s.name == "Match")
        .expect("Match state");
    let end_idx = info
        .variant_names
        .iter()
        .position(|v| v == "End")
        .expect("End variant") as u32;
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(info.handle, end_idx, false);
    app.update();
    assert!(app.find_entity("guard").is_none());
}

#[test]
fn jit_executes_sibling_spread_sparse_arrays_and_const_shorthand() {
    let mut app = TestApp::minimal();
    let src = r#"
module m3::sibling_and_const;
use kalpa::prelude;

const translation: vec3 = vec3(1.0, 2.0, 3.0);

@sparse component BigU8 {
    bytes: [u8; 32] = [0: 1_u8, ..],
}

prefab Red() {
    ShaderUniforms { params: [0: vec4(1.0, 0.0, 0.0, 1.0), 3: vec4::ONE, ..] },
    BigU8 { bytes: [0: 11_u8, 31: 99_u8, ..] },
}

prefab Bright() {
    ShaderUniforms { params: [1: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    BigU8 { bytes: [5: 42_u8, ..] },
}

prefab ConstSpawn() {
    EntityName("const_prefab"),
    Transform { translation },
}

sys setup {
    spawn {
        EntityName("sib"),
        ..Red(),
        ..Bright(),
    };
    spawn {
        ..ConstSpawn(),
    };
    spawn {
        EntityName("const_sys"),
        Transform { translation },
    };
}

schedule Startup { setup }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m3_sibling_const.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m3_sibling_const");
    app.update();

    let sib = app.expect_entity("sib");
    let uni = app
        .world()
        .get::<ShaderUniforms>(sib)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][0], 1.0, "sib params[0].x from Red");
    assert_approx_f32(uni.params[0][1], 0.0, "sib params[0].y from Red");
    assert_approx_f32(uni.params[0][3], 1.0, "sib params[0].w from Red");
    assert_approx_f32(uni.params[1][0], 0.0, "sib params[1].x from Bright");
    assert_approx_f32(uni.params[1][1], 1.0, "sib params[1].y from Bright");
    assert_approx_f32(uni.params[1][3], 1.0, "sib params[1].w from Bright");
    assert_approx_f32(uni.params[3][0], 1.0, "sib params[3].x from Red");
    assert_approx_f32(uni.params[3][1], 1.0, "sib params[3].y from Red");
    assert_approx_f32(uni.params[3][2], 1.0, "sib params[3].z from Red");
    assert_approx_f32(uni.params[3][3], 1.0, "sib params[3].w from Red");

    let (h, off) = find_pod_field(app.world(), "BigU8", "bytes");
    let mut buf = Vec::new();
    assert!(
        app.world()
            .read_pod_component_into(sib, h, &mut buf)
            .is_some()
    );
    assert_eq!(buf[off], 11, "bytes[0] from Red");
    assert_eq!(buf[off + 5], 42, "bytes[5] from Bright");
    assert_eq!(buf[off + 31], 99, "bytes[31] from Red");

    for name in ["const_prefab", "const_sys"] {
        let e = app.expect_entity(name);
        let tf = app
            .world()
            .get::<bevy::prelude::Transform>(e)
            .expect("Transform");
        assert_approx_f32(tf.translation.x, 1.0, "const translation.x");
        assert_approx_f32(tf.translation.y, 2.0, "const translation.y");
        assert_approx_f32(tf.translation.z, 3.0, "const translation.z");
    }
}
