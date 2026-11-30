//! Opaque-box Kratu v0.2 E2E runtime test suite (Tiers 1–4 across F1–F11).
//!
//! Executes `.kratu` scripts inside a headless Bevy `App` (`MinimalPlugins` + `StatesPlugin` +
//! `KalpaPlugin`) via Cranelift JIT, inspecting live Bevy components (`Transform`, `GlobalTransform`,
//! `ChildOf`, `SurfaceParams`, `ShaderUniforms`, `LightParams`, `KalpaDespawnOnExit`),
//! `DynamicStates`, `KalpaInspectorExt` POD components/resources, and `AssetServer` `UseScanner`
//! DAG cascades + LKG rollbacks.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use std::time::Duration;

use bevy::asset::{AssetEvent, AssetServer, Assets};
use bevy::ecs::message::Messages;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::{ChildOf, GlobalTransform, Time, Transform, World};
use bevy::time::Fixed;
use common::{TempAssetDir, TestApp, assert_approx_f32};
use kalpa_abi::HandleId;
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaDespawnOnExit, KalpaInspectorExt, KalpaModuleAsset,
    KalpaWorldExt, KratuAssetRegistry, KratuAssetStatus, KratuLoadError, LightParams, ModId,
    ShaderUniforms, SurfaceParams,
};

/// Loads `src` via `reload_kratu_source` (requiring clean compile and load) and returns `ModId`.
fn load_kratu(app: &mut TestApp, src: &str, file_name: &str) -> ModId {
    app.world_mut()
        .reload_kratu_source(src, file_name, DEFAULT_MOD_HEAP_LIMIT)
        .unwrap_or_else(|e| panic!("failed to load `{file_name}`: {e}"))
}

/// Attempts to load `src`, expecting failure (e.g. `KratuLoadError::Diagnostics`).
fn try_load_kratu(app: &mut TestApp, src: &str, file_name: &str) -> Result<ModId, KratuLoadError> {
    app.world_mut()
        .reload_kratu_source(src, file_name, DEFAULT_MOD_HEAP_LIMIT)
}

/// Looks up `(HandleId, field_offset)` for a named Kalpa POD component or resource and its field.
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

/// Reads a `u32` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_u32(world: &World, res_name: &str, field_name: &str) -> u32 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

/// Reads an `i32` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_i32(world: &World, res_name: &str, field_name: &str) -> i32 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    i32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

/// Reads an `f32` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_f32(world: &World, res_name: &str, field_name: &str) -> f32 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

/// Reads a `bool` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_bool(world: &World, res_name: &str, field_name: &str) -> bool {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    buf[off] != 0
}

/// Reads a `u8` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_u8(world: &World, res_name: &str, field_name: &str) -> u8 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    buf[off]
}

/// Reads a `u16` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_u16(world: &World, res_name: &str, field_name: &str) -> u16 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    u16::from_le_bytes(buf[off..off + 2].try_into().expect("2 bytes"))
}

/// Reads an `i16` field from a live POD resource via `KalpaInspectorExt`.
fn read_res_i16(world: &World, res_name: &str, field_name: &str) -> i16 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_resource_into(h, &mut buf),
        "resource `{res_name}` not registered"
    );
    i16::from_le_bytes(buf[off..off + 2].try_into().expect("2 bytes"))
}

/// Reads a `u32` field from a live POD component on `entity`.
fn read_comp_u32(
    world: &World,
    entity: bevy::prelude::Entity,
    comp_name: &str,
    field_name: &str,
) -> u32 {
    let (h, off) = find_pod_field(world, comp_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_component_into(entity, h, &mut buf).is_some(),
        "entity missing `{comp_name}`"
    );
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

/// Reads an `f32` field from a live POD component on `entity`.
fn read_comp_f32(
    world: &World,
    entity: bevy::prelude::Entity,
    comp_name: &str,
    field_name: &str,
) -> f32 {
    let (h, off) = find_pod_field(world, comp_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_component_into(entity, h, &mut buf).is_some(),
        "entity missing `{comp_name}`"
    );
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

/// Reads a `u8` field (e.g. FSM state discriminant) from a live POD component on `entity`.
fn read_comp_u8(
    world: &World,
    entity: bevy::prelude::Entity,
    comp_name: &str,
    field_name: &str,
) -> u8 {
    let (h, off) = find_pod_field(world, comp_name, field_name);
    let mut buf = Vec::new();
    assert!(
        world.read_pod_component_into(entity, h, &mut buf).is_some(),
        "entity missing `{comp_name}`"
    );
    buf[off]
}

/// Reads a `bool` field from a live POD component on `entity`.
fn read_comp_bool(
    world: &World,
    entity: bevy::prelude::Entity,
    comp_name: &str,
    field_name: &str,
) -> bool {
    read_comp_u8(world, entity, comp_name, field_name) != 0
}

/// Looks up a registered dynamic state's `HandleId` and variant discriminant by name.
fn state_variant_handle(world: &World, state_name: &str, variant_name: &str) -> (HandleId, u32) {
    let info = world
        .list_dynamic_states()
        .into_iter()
        .find(|s| s.name == state_name)
        .unwrap_or_else(|| panic!("missing dynamic state `{state_name}`"));
    let idx = info
        .variant_names
        .iter()
        .position(|v| v == variant_name)
        .unwrap_or_else(|| panic!("missing variant `{state_name}::{variant_name}`"));
    (info.handle, idx as u32)
}

/// Queues a `DynamicStates` transition by state & variant names and runs one `app.update()`.
fn transition_state(app: &mut TestApp, state_name: &str, variant_name: &str) {
    let (h, idx) = state_variant_handle(app.world(), state_name, variant_name);
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(h, idx, false);
    app.update();
}

/// Spins `app.update()` in a bounded loop until `ready(world)` returns true.
fn spin_until(app: &mut TestApp, mut ready: impl FnMut(&World) -> bool) {
    for _ in 0..120 {
        app.update();
        if ready(app.world()) {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Presses `key` for one frame (`update()`), then clears `ButtonInput<KeyCode>`.
fn pulse_key(app: &mut TestApp, key: KeyCode) {
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(key);
    app.world_mut().insert_resource(keys);
    app.update();
    app.world_mut()
        .insert_resource(ButtonInput::<KeyCode>::default());
}

// ============================================================================
// TIER 1: LIVE RUNTIME HAPPY-PATH TESTS (F1..F11, >= 5 each -> 55 tests)
// ============================================================================

// --- F1: `use kalpa::prelude;` (5 tests) ---

#[test]
fn t1_f01_01_prelude_standard_components_resources_and_math() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f01_01;
use kalpa::prelude;

resource Probe { layout_sz: u32 = 0 }

sys setup {
    spawn {
        EntityName("prelude_box"),
        Transform {
            translation: vec3(2.0, 3.0, 4.0),
            rotation: math::quat_from_euler(vec3(0.0, 1.5708, 0.0)),
        },
        SurfaceParams { base_color: vec4(0.2, 0.4, 0.6, 1.0), metallic: 0.7 },
        LightParams { intensity: 2500.0 },
    };
}

sys read_layout(layout: &TransformLayout, probe: &mut Probe) {
    probe.layout_sz = layout.size;
}

schedule Startup { setup }
schedule Update { read_layout }
"#;
    load_kratu(&mut app, src, "f01_01.kratu");
    app.update();

    let e = app.expect_entity("prelude_box");
    assert_approx_f32(app.translation(e).x, 2.0, "translation.x");
    assert_approx_f32(app.translation(e).y, 3.0, "translation.y");
    let surf = app.world().get::<SurfaceParams>(e).expect("SurfaceParams");
    assert_approx_f32(surf.metallic, 0.7, "metallic");
    let light = app.world().get::<LightParams>(e).expect("LightParams");
    assert_approx_f32(light.intensity, 2500.0, "intensity");
    assert_eq!(read_res_u32(app.world(), "Probe", "layout_sz"), 48);
}

#[test]
fn t1_f01_02_prelude_coexists_with_explicit_extern() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f01_02;
extern resource FrameTime;
use kalpa::prelude;
extern component Transform, EntityName;

sys setup {
    spawn { EntityName("coexist"), Transform { translation: vec3(1.0, 0.0, 0.0) } };
}

sys step(t: &FrameTime) {
    let _dt = t.fixed_dt;
    query(tf: &mut Transform).update(|c| { c.tf.translation.x += 2.0; });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    load_kratu(&mut app, src, "f01_02.kratu");
    app.update();
    app.run_fixed();
    let e = app.expect_entity("coexist");
    assert_approx_f32(app.translation(e).x, 3.0, "coexist advance");
}

#[test]
fn t1_f01_03_prelude_skipped_by_asset_scanner_and_disk_use_cascades() {
    let tmp = TempAssetDir::new("v02_f01_prelude_scanner");
    tmp.write("helper_mod.kratu", "module rt::helper_mod;\n");
    tmp.write(
        "main.kratu",
        r#"
module rt::f01_03;
use kalpa::prelude;
use rt::helper_mod;

sys setup {
    spawn { EntityName("scanned_box"), Transform { translation: vec3::ZERO } };
}
sys move_box {
    query(tf: &mut Transform).update(|c| { c.tf.translation.x += 1.5; });
}
schedule Startup { setup }
schedule FixedUpdate { move_box }
"#,
    );

    let mut app = TestApp::with_asset_dir(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let main_h = server.load::<KalpaModuleAsset>("main.kratu");

    spin_until(&mut app, |w| {
        w.resource::<KratuAssetRegistry>()
            .mod_id_for(main_h.id())
            .is_some()
    });

    let reg = app.world().resource::<KratuAssetRegistry>();
    let mod_id = reg.mod_id_for(main_h.id()).expect("loaded mod_id");
    assert!(
        !reg.has_lkg_failure(),
        "prelude must not trigger missing-asset failure"
    );
    assert!(
        reg.statuses().any(|(id, _, st)| {
            id == main_h.id() && matches!(st, KratuAssetStatus::Loaded { .. })
        })
    );

    let asset = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&main_h)
        .expect("KalpaModuleAsset");
    assert_eq!(
        asset.dependencies.len(),
        1,
        "only helper_mod should be a disk dependency"
    );
    let dep_id = asset.dependencies[0].id();

    app.run_fixed();
    let box_e = app.expect_entity("scanned_box");
    assert_approx_f32(app.translation(box_e).x, 1.5, "initial step");

    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: dep_id });
    app.update();
    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(main_h.id()),
        Some(mod_id),
        "editing helper_mod must cascade reload in-place"
    );
}

#[test]
fn t1_f01_04_prelude_duplicate_use_idempotent_at_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f01_04;
use kalpa::prelude;
use kalpa::prelude;

sys setup {
    spawn { EntityName("dup_use"), Transform { translation: vec3(4.0, 5.0, 6.0) } };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f01_04.kratu");
    app.update();
    let e = app.expect_entity("dup_use");
    assert_approx_f32(app.translation(e).y, 5.0, "dup use translation.y");
}

#[test]
fn t1_f01_05_prelude_despawn_on_exit_and_child_of() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f01_05;
use kalpa::prelude;

state Phase { @default Live, Done }

sys setup {
    spawn {
        EntityName("parent"),
        DespawnOnExit(Phase::Live),
        Transform { translation: vec3(1.0, 0.0, 0.0) },
        children [
            spawn {
                EntityName("child"),
                Transform { translation: vec3(0.0, 2.0, 0.0) },
            },
        ],
    };
}
schedule OnEnter(Phase::Live) { setup }
"#;
    load_kratu(&mut app, src, "f01_05.kratu");
    app.update();

    let p = app.expect_entity("parent");
    let c = app.expect_entity("child");
    assert_eq!(app.world().get::<ChildOf>(c).map(ChildOf::parent), Some(p));
    assert!(app.world().get::<KalpaDespawnOnExit>(p).is_some());

    transition_state(&mut app, "Phase", "Done");
    assert!(app.find_entity("parent").is_none());
    assert!(app.find_entity("child").is_none());
}

// --- F2: `Option<&T>` / `.is_some()` / `.is_none()` (5 tests) ---

#[test]
fn t1_f02_01_opt_query_is_some_is_none_absent_vs_present() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f02_01;
use kalpa::prelude;

component Hp { v: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { EntityName("with_sh"), Hp { v: 10.0 }, Shield { pts: 5.0 } };
    spawn { EntityName("no_sh"), Hp { v: 10.0 } };
}

sys step {
    query(hp: &mut Hp, sh: Option<&Shield>).update(|c| {
        if c.sh.is_some() {
            c.hp.v += 1.0;
        }
        if c.sh.is_none() {
            c.hp.v += 100.0;
        }
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    load_kratu(&mut app, src, "f02_01.kratu");
    app.update();
    app.run_fixed();

    let e1 = app.expect_entity("with_sh");
    let e2 = app.expect_entity("no_sh");
    assert_approx_f32(
        read_comp_f32(app.world(), e1, "Hp", "v"),
        11.0,
        "present shield",
    );
    assert_approx_f32(
        read_comp_f32(app.world(), e2, "Hp", "v"),
        110.0,
        "absent shield",
    );
}

#[test]
fn t1_f02_02_opt_mut_query_filter_and_write_through() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f02_02;
use kalpa::prelude;

component Hp { v: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { EntityName("e1"), Hp { v: 10.0 }, Shield { pts: 5.0 } };
    spawn { EntityName("e2"), Hp { v: 10.0 } };
}

sys drain {
    query(hp: &mut Hp, sh: Option<&mut Shield>)
        .filter(|c| c.sh.is_some())
        .update(|c| {
            if let Some(s) = c.sh {
                s.pts -= 2.0;
            }
            c.hp.v += 1.0;
        });
}

schedule Startup { setup }
schedule FixedUpdate { drain }
"#;
    load_kratu(&mut app, src, "f02_02.kratu");
    app.update();
    app.run_fixed();

    let e1 = app.expect_entity("e1");
    let e2 = app.expect_entity("e2");
    assert_approx_f32(
        read_comp_f32(app.world(), e1, "Shield", "pts"),
        3.0,
        "e1 shield",
    );
    assert_approx_f32(read_comp_f32(app.world(), e1, "Hp", "v"), 11.0, "e1 hp");
    assert_approx_f32(
        read_comp_f32(app.world(), e2, "Hp", "v"),
        10.0,
        "e2 hp untouched",
    );
}

#[test]
fn t1_f02_03_opt_query_is_none_triggers_fsm_on_remove() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f02_03;
use kalpa::prelude;

component Brain { ready: bool = true, drop_shield: bool = false }
@sparse component Shield { pts: f32 = 10.0 }

fsm Boss for entity query(ai: &mut Brain, sh: Option<&Shield>) {
    @default Shielded,
    Exposed,
    transition Shielded -> Exposed when |c| c.sh.is_none() && c.ai.ready;
}

sys setup {
    spawn { EntityName("boss"), Boss::Shielded, Brain {}, Shield {} };
}

sys maybe_strip(input: &InputSnapshot) {
    if input.just_pressed(Key::K) {
        query(e: Entity).named("boss").for_each(|c| {
            remove<Shield>(c.e);
        });
    }
}

schedule Startup { setup }
schedule Update { maybe_strip }
schedule FixedUpdate { Boss }
"#;
    load_kratu(&mut app, src, "f02_03.kratu");
    app.update();
    app.run_fixed();

    let boss = app.expect_entity("boss");
    assert_eq!(
        read_comp_u8(app.world(), boss, "Boss", "state"),
        0,
        "still Shielded"
    );

    pulse_key(&mut app, KeyCode::KeyK);
    app.run_fixed();
    assert_eq!(
        read_comp_u8(app.world(), boss, "Boss", "state"),
        1,
        "now Exposed"
    );
}

#[test]
fn t1_f02_04_opt_stored_niche_layouts_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f02_04;
use kalpa::prelude;

enum Tier { @default Low = 0, High = 1 }

component Bundle {
    ent: Option<Entity> = None,
    flag: Option<bool> = None,
    tier: Option<Tier> = None,
    pos: Option<vec3> = None,
}

resource Tally {
    some_cnt: u32 = 0,
    none_cnt: u32 = 0,
    pos_x: f32 = 0.0,
}

sys setup {
    spawn {
        EntityName("holder"),
        Bundle {
            ent: None,
            flag: Some(false),
            tier: Some(Tier::High),
            pos: Some(vec3(9.0, 2.0, 3.0)),
        },
    };
}

sys check_all(tally: &mut Tally) {
    tally.some_cnt = 0_u32;
    tally.none_cnt = 0_u32;
    query(e: Entity, b: &Bundle).for_each(|c| {
        if c.b.ent.is_none() { tally.none_cnt += 1_u32; }
        if c.b.flag.is_some() { tally.some_cnt += 1_u32; }
        if c.b.tier.is_some() { tally.some_cnt += 1_u32; }
        if c.b.pos.is_some() { tally.some_cnt += 1_u32; }
        let e_opt: Option<Entity> = Some(c.e);
        if e_opt.is_some() { tally.some_cnt += 1_u32; }
        tally.pos_x = c.b.pos.unwrap_or(vec3::ZERO).x;
    });
}

schedule Startup { setup }
schedule FixedUpdate { check_all }
"#;
    load_kratu(&mut app, src, "f02_04.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Tally", "none_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Tally", "some_cnt"), 4);
    assert_approx_f32(
        read_res_f32(app.world(), "Tally", "pos_x"),
        9.0,
        "unwrap_or x",
    );
}

#[test]
fn t1_f02_05_opt_query_sparse_and_any_count() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f02_05;

@sparse component Mark { v: u32 = 7 }
component Base { id: u32 = 0 }
resource Out { has_any: bool = false, missing: u32 = 0, present_sum: u32 = 0 }

sys setup {
    spawn { Base { id: 1_u32 }, Mark { v: 10_u32 } };
    spawn { Base { id: 2_u32 } };
    spawn { Base { id: 3_u32 } };
}

sys count_it(out: &mut Out) {
    out.has_any = query(m: Option<&Mark>).with<Base>().any(|c| c.m.is_some());
    out.missing = query(m: Option<&Mark>).with<Base>().filter(|c| c.m.is_none()).count() as u32;
    out.present_sum = 0_u32;
    query(m: Option<&Mark>).with<Base>().for_each(|c| {
        if let Some(mk) = c.m {
            out.present_sum += mk.v;
        }
    });
}

schedule Startup { setup }
schedule FixedUpdate { count_it }
"#;
    load_kratu(&mut app, src, "f02_05.kratu");
    app.update();
    app.run_fixed();

    assert!(read_res_bool(app.world(), "Out", "has_any"));
    assert_eq!(read_res_u32(app.world(), "Out", "missing"), 2);
    assert_eq!(read_res_u32(app.world(), "Out", "present_sum"), 10);
}

// --- F3: Sparse Fixed-Array Initialization (5 tests) ---

#[test]
fn t1_f03_01_sparse_array_shader_uniforms_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f03_01;
use kalpa::prelude;

sys setup {
    spawn {
        EntityName("fx_quad"),
        ShaderUniforms {
            params: [0: vec4(1.0, 2.0, 3.0, 4.0), 5: vec4(9.0, 8.0, 7.0, 6.0), ..],
        },
    };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f03_01.kratu");
    app.update();

    let e = app.expect_entity("fx_quad");
    let uni = app
        .world()
        .get::<ShaderUniforms>(e)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][0], 1.0, "params[0].x");
    assert_approx_f32(uni.params[0][3], 4.0, "params[0].w");
    assert_approx_f32(uni.params[1][0], 0.0, "params[1].x default");
    assert_approx_f32(uni.params[4][2], 0.0, "params[4].z default");
    assert_approx_f32(uni.params[5][0], 9.0, "params[5].x");
    assert_approx_f32(uni.params[7][3], 0.0, "params[7].w default");
}

#[test]
fn t1_f03_02_sparse_array_out_of_order_lanes_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f03_02;

resource Out { l0: u32 = 0, l1: u32 = 0, l2: u32 = 0, l4: u32 = 0, f2: f32 = 0.0 }

sys eval(out: &mut Out) {
    let arr: [u32; 5] = [4: 99_u32, 1: 11_u32, ..];
    let one: [f32; 3] = [2: 3.5, ..];
    out.l0 = arr[0];
    out.l1 = arr[1];
    out.l2 = arr[2];
    out.l4 = arr[4];
    out.f2 = one[2];
}
schedule FixedUpdate { eval }
"#;
    load_kratu(&mut app, src, "f03_02.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Out", "l0"), 0);
    assert_eq!(read_res_u32(app.world(), "Out", "l1"), 11);
    assert_eq!(read_res_u32(app.world(), "Out", "l2"), 0);
    assert_eq!(read_res_u32(app.world(), "Out", "l4"), 99);
    assert_approx_f32(read_res_f32(app.world(), "Out", "f2"), 3.5, "one[2]");
}

#[test]
fn t1_f03_03_sparse_array_struct_and_quat_default_bytes() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f03_03;

struct Item { hp: f32 = 42.0, active: bool = true }
resource Out { hp0: f32 = 0.0, hp1: f32 = 0.0, act2: bool = false, w1: f32 = 0.0 }

sys eval(out: &mut Out) {
    let items: [Item; 3] = [1: Item { hp: 10.0 }, ..];
    let qs: [quat; 2] = [0: quat(0.0, 1.0, 0.0, 0.0), ..];
    out.hp0 = items[0].hp;
    out.hp1 = items[1].hp;
    out.act2 = items[2].active;
    out.w1 = qs[1].w;
}
schedule FixedUpdate { eval }
"#;
    load_kratu(&mut app, src, "f03_03.kratu");
    app.update();
    app.run_fixed();

    assert_approx_f32(
        read_res_f32(app.world(), "Out", "hp0"),
        42.0,
        "items[0].hp default",
    );
    assert_approx_f32(
        read_res_f32(app.world(), "Out", "hp1"),
        10.0,
        "items[1].hp override",
    );
    assert!(
        read_res_bool(app.world(), "Out", "act2"),
        "items[2].active default true"
    );
    assert_approx_f32(
        read_res_f32(app.world(), "Out", "w1"),
        1.0,
        "qs[1] quat::IDENTITY.w",
    );
}

#[test]
fn t1_f03_04_sparse_array_in_const_and_component_default() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f03_04;
use kalpa::prelude;

const WEIGHTS: [f32; 4] = [0: 1.0, 3: 0.5, ..];
component Slots { vals: [u32; 4] = [2: 7_u32, ..] }
resource Out { w1: f32 = 9.0, w3: f32 = 0.0, v0: u32 = 9, v2: u32 = 0 }

sys setup {
    spawn { EntityName("slots"), Slots {} };
}

sys read_it(out: &mut Out) {
    out.w1 = WEIGHTS[1];
    out.w3 = WEIGHTS[3];
    query(s: &Slots).for_each(|c| {
        out.v0 = c.s.vals[0];
        out.v2 = c.s.vals[2];
    });
}
schedule Startup { setup }
schedule FixedUpdate { read_it }
"#;
    load_kratu(&mut app, src, "f03_04.kratu");
    app.update();
    app.run_fixed();

    assert_approx_f32(read_res_f32(app.world(), "Out", "w1"), 0.0, "WEIGHTS[1]");
    assert_approx_f32(read_res_f32(app.world(), "Out", "w3"), 0.5, "WEIGHTS[3]");
    assert_eq!(read_res_u32(app.world(), "Out", "v0"), 0);
    assert_eq!(read_res_u32(app.world(), "Out", "v2"), 7);
}

#[test]
fn t1_f03_05_sparse_array_const_index_and_inline_str() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f03_05;

const IDX: u32 = 2_u32;
resource Out { a2: i32 = 0, s0_empty: bool = false, s1_ok: bool = false }

sys eval(out: &mut Out) {
    let a: [i32; 4] = [IDX: 55, ..];
    let all_def: [i32; 3] = [..];
    let strs: [InlineStr<16>; 3] = [1: "hi", ..];
    out.a2 = a[2] + all_def[1];
    out.s0_empty = strs[0].len() == 0_u32;
    out.s1_ok = strs[1].len() == 2_u32;
}
schedule FixedUpdate { eval }
"#;
    load_kratu(&mut app, src, "f03_05.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_i32(app.world(), "Out", "a2"), 55);
    assert!(read_res_bool(app.world(), "Out", "s0_empty"));
    assert!(read_res_bool(app.world(), "Out", "s1_ok"));
}

// --- F4: Bidirectional Integer Literal Inference (5 tests) ---

#[test]
fn t1_f04_01_int_infer_compound_assign_and_arith_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f04_01;

resource Stats { hits: u32 = 10, delta: i16 = 0, mask: u8 = 1, calc: u32 = 0 }

sys step(stats: &mut Stats) {
    stats.hits += 1;
    stats.delta -= 5;
    stats.mask <<= 2;
    let x: u32 = stats.hits - 1;
    let y = 10 + stats.hits;
    stats.calc = x + y;
}
schedule FixedUpdate { step }
"#;
    load_kratu(&mut app, src, "f04_01.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Stats", "hits"), 11);
    assert_eq!(read_res_i16(app.world(), "Stats", "delta"), -5);
    assert_eq!(read_res_u8(app.world(), "Stats", "mask"), 4);
    assert_eq!(read_res_u32(app.world(), "Stats", "calc"), 10 + 21);
}

#[test]
fn t1_f04_02_int_infer_spawn_batch_and_for_ranges_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f04_02;
use kalpa::prelude;

tag Unit;
resource Acc { sum_u32: u32 = 0, sum_u16: u16 = 0, spawned: u32 = 0 }

sys setup(acc: &mut Acc) {
    let count: u32 = 4;
    spawn_batch(0..count, |_i| {
        EntityName("batch_unit"),
        Unit,
    });
    let n: u32 = 3;
    for j in 0..n {
        acc.sum_u32 += j;
    }
    let lim: u16 = 2;
    for k in 0..=lim {
        acc.sum_u16 += k;
    }
}

sys tally(acc: &mut Acc) {
    acc.spawned = query(e: Entity).with<Unit>().count() as u32;
}
schedule Startup { setup }
schedule FixedUpdate { tally }
"#;
    load_kratu(&mut app, src, "f04_02.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(app.count_named("batch_unit"), 4);
    assert_eq!(read_res_u32(app.world(), "Acc", "sum_u32"), 3); // 0 + 1 + 2
    assert_eq!(read_res_u16(app.world(), "Acc", "sum_u16"), 3); // 0 + 1 + 2
    assert_eq!(read_res_u32(app.world(), "Acc", "spawned"), 4);
}

#[test]
fn t1_f04_03_int_infer_if_and_match_arms_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f04_03;

resource Out { count: u32 = 0, pts: u16 = 0 }

sys eval(out: &mut Out) {
    let flag = out.count == 0;
    let count: u32 = if flag { 3 } else { 1 };
    let tier: u8 = 1;
    let pts: u16 = match tier {
        0 => 10,
        1 => 25,
        _ => 50,
    };
    out.count = count;
    out.pts = pts;
}
schedule FixedUpdate { eval }
"#;
    load_kratu(&mut app, src, "f04_03.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Out", "count"), 3);
    assert_eq!(read_res_u16(app.world(), "Out", "pts"), 25);
}

#[test]
fn t1_f04_04_int_infer_struct_fields_and_fn_args_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f04_04;
use kalpa::prelude;

component SmallData { byte_val: u8 = 0, small: i8 = 0 }
resource Out { v: u8 = 0 }

fn scale_u8(v: u8, mul: u8) -> u8 {
    v * mul
}

sys setup {
    let scaled = scale_u8(3, 4);
    spawn { EntityName("sd"), SmallData { byte_val: scaled + 188, small: -5 } };
}

sys read_it(out: &mut Out) {
    query(d: &SmallData).for_each(|c| {
        out.v = c.d.byte_val;
    });
}
schedule Startup { setup }
schedule FixedUpdate { read_it }
"#;
    load_kratu(&mut app, src, "f04_04.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u8(app.world(), "Out", "v"), 200);
}

#[test]
fn t1_f04_05_int_infer_comparison_and_array_elements_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f04_05;

resource Out { ok: bool = false, sum: u8 = 0 }

sys eval(out: &mut Out) {
    let a: u64 = 10;
    let b: u8 = 250;
    out.ok = a > 5 && 3 < a && a != 0 && b == 250;
    let arr: [u8; 3] = [1, 2, 240];
    out.sum = arr[0] + arr[1] + arr[2];
}
schedule FixedUpdate { eval }
"#;
    load_kratu(&mut app, src, "f04_05.kratu");
    app.update();
    app.run_fixed();

    assert!(read_res_bool(app.world(), "Out", "ok"));
    assert_eq!(read_res_u8(app.world(), "Out", "sum"), 243);
}

// --- F5: Destructured Query Closures `|(a, b)|` (5 tests) ---

#[test]
fn t1_f05_01_destruct_update_and_for_each_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f05_01;
use kalpa::prelude;

component Vel { v: vec3 = vec3(2.0, 3.0, 0.0) }
resource Sum { x: f32 = 0.0 }

sys setup {
    spawn { EntityName("mover"), Transform {}, Vel {} };
}

sys step(sum: &mut Sum) {
    query(e: Entity, tf: &mut Transform, vel: &Vel).update(|(e, tf, vel)| {
        let _id = e;
        tf.translation += vel.v;
    });
    query(e: Entity, tf: &Transform, vel: &Vel).for_each(|(_, tf, _)| {
        sum.x += tf.translation.x;
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    load_kratu(&mut app, src, "f05_01.kratu");
    app.update();
    app.run_fixed();

    let e = app.expect_entity("mover");
    assert_approx_f32(app.translation(e).x, 2.0, "translation.x");
    assert_approx_f32(app.translation(e).y, 3.0, "translation.y");
    assert_approx_f32(read_res_f32(app.world(), "Sum", "x"), 2.0, "sum.x");
}

#[test]
fn t1_f05_02_destruct_filter_any_trigger_send_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f05_02;

component Hp { cur: f32 = 10.0 }
tag Active;
event Pulse { val: f32 }
message Score { pts: i32 }
resource Out { any_ok: bool = false, ev_sum: f32 = 0.0, msg_sum: i32 = 0 }

sys setup {
    spawn { Hp { cur: 12.0 }, Active };
}

sys run_chain(out: &mut Out) {
    out.any_ok = query(hp: &Hp, e: Entity)
        .with<Active>()
        .filter(|(hp, _)| hp.cur > 0.0)
        .any(|(_, _)| true);

    let _t = query(hp: &Hp, e: Entity)
        .filter(|(hp, _)| hp.cur > 5.0)
        .trigger(|(hp, _)| Pulse { val: hp.cur });

    let _s = query(hp: &Hp, e: Entity)
        .send(|(hp, _)| Score { pts: hp.cur as i32 });
}

sys read_msgs(out: &mut Out) {
    out.msg_sum += messages<Score>().reduce(0, |acc, m| acc + m.pts);
}

on Pulse(ev, out: &mut Out) {
    out.ev_sum += ev.val;
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { run_chain, read_msgs } }
"#;
    load_kratu(&mut app, src, "f05_02.kratu");
    app.update();
    app.run_fixed();

    assert!(read_res_bool(app.world(), "Out", "any_ok"));
    assert_approx_f32(read_res_f32(app.world(), "Out", "ev_sum"), 12.0, "ev_sum");
    assert_eq!(read_res_i32(app.world(), "Out", "msg_sum"), 12);
}

#[test]
fn t1_f05_03_destruct_reduce_query_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f05_03;

component PartA { x: i32 = 3 }
component PartB { y: i32 = 4 }
resource Totals { one: i32 = 0, two: i32 = 0 }

sys setup {
    spawn { PartA { x: 3 }, PartB { y: 4 } };
    spawn { PartA { x: 5 }, PartB { y: 6 } };
}

sys sum_parts(tot: &mut Totals) {
    tot.one = query(a: &PartA).reduce(0, |acc, (a,)| acc + a.x);
    tot.two = query(a: &PartA, b: &PartB).reduce(0, |acc, (a, b)| acc + a.x + b.y);
}

schedule Startup { setup }
schedule FixedUpdate { sum_parts }
"#;
    load_kratu(&mut app, src, "f05_03.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_i32(app.world(), "Totals", "one"), 8);
    assert_eq!(read_res_i32(app.world(), "Totals", "two"), 18);
}

#[test]
fn t1_f05_04_destruct_wildcards_and_single_term_parens() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f05_04;
use kalpa::prelude;

component CompA { v: f32 = 1.0 }
component CompB { v: f32 = 2.0 }

sys setup {
    spawn { EntityName("t"), Transform {}, CompA {}, CompB {} };
}

sys move_all {
    query(tf: &mut Transform, a: &CompA, b: &CompB).update(|(tf, _, _)| {
        tf.translation.y += 1.0;
    });
    query(tf: &mut Transform).update(|(tf)| {
        tf.translation.x += 2.0;
    });
    query(tf: &mut Transform).update(|(tf,)| {
        tf.translation.z += 3.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { move_all }
"#;
    load_kratu(&mut app, src, "f05_04.kratu");
    app.update();
    app.run_fixed();

    let e = app.expect_entity("t");
    assert_approx_f32(app.translation(e).x, 2.0, "x");
    assert_approx_f32(app.translation(e).y, 1.0, "y");
    assert_approx_f32(app.translation(e).z, 3.0, "z");
}

#[test]
fn t1_f05_05_destruct_with_optional_col_and_fsm_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f05_05;
use kalpa::prelude;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }
component Brain { ready: bool = true, timer: f32 = 0.0 }

fsm Ai for entity require(Transform) query(tf: &mut Transform, ai: &mut Brain) {
    @default Idle,
    Active,
    transition Idle -> Active
        when |(tf, ai)| ai.ready && tf.translation.x > 0.0
        do |(_, ai)| { ai.timer = 7.5; };
}

sys setup {
    spawn { EntityName("s_ent"), Hp { cur: 10.0 }, Shield { pts: 5.0 } };
    spawn { EntityName("no_s"), Hp { cur: 10.0 } };
    spawn { EntityName("fsm_e"), Ai::Idle, Transform { translation: vec3(2.0, 0.0, 0.0) }, Brain {} };
}

sys tick_dmg {
    query(hp: &mut Hp, sh: ?&mut Shield).update(|(hp, sh)| {
        if sh.is_some() {
            if let Some(s) = sh {
                s.pts -= 1.0;
            }
        } else {
            hp.cur -= 1.0;
        }
    });
}

schedule Startup { setup }
schedule FixedUpdate { tick_dmg, Ai }
"#;
    load_kratu(&mut app, src, "f05_05.kratu");
    app.update();
    app.run_fixed();

    let s_ent = app.expect_entity("s_ent");
    let no_s = app.expect_entity("no_s");
    let fsm_e = app.expect_entity("fsm_e");
    assert_approx_f32(
        read_comp_f32(app.world(), s_ent, "Shield", "pts"),
        4.0,
        "shield pts",
    );
    assert_approx_f32(read_comp_f32(app.world(), no_s, "Hp", "cur"), 9.0, "hp cur");
    assert_eq!(
        read_comp_u8(app.world(), fsm_e, "Ai", "state"),
        1,
        "Ai transitioned to Active"
    );
    assert_approx_f32(
        read_comp_f32(app.world(), fsm_e, "Brain", "timer"),
        7.5,
        "do timer",
    );
}

// --- F6: `single(...)` + `let Some(...) = ... else` + Tuple Pattern Destructuring (6 tests) ---

#[test]
fn t1_f06_01_single_exact_one_match_happy_path() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_01;
use kalpa::prelude;

tag BossTag;
resource Cache { x: f32 = 0.0, hits: u32 = 0 }

sys setup {
    spawn { EntityName("boss"), BossTag, Transform { translation: vec3(3.5, 0.0, 0.0) } };
}

sys track(cache: &mut Cache) {
    let Some((_b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        return;
    };
    cache.x = b_tf.translation.x;
    cache.hits += 1_u32;
}
schedule Startup { setup }
schedule FixedUpdate { track }
"#;
    load_kratu(&mut app, src, "f06_01.kratu");
    app.update();
    app.run_fixed();

    assert_approx_f32(read_res_f32(app.world(), "Cache", "x"), 3.5, "boss x");
    assert_eq!(read_res_u32(app.world(), "Cache", "hits"), 1);
}

#[test]
fn t1_f06_02_single_zero_matches_runs_else() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_02;
use kalpa::prelude;

tag BossTag;
resource Probe { missed: u32 = 0, hit: u32 = 0 }

sys check_boss(probe: &mut Probe) {
    let Some((_, _)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        probe.missed += 1_u32;
        return;
    };
    probe.hit += 1_u32;
}
schedule FixedUpdate { check_boss }
"#;
    load_kratu(&mut app, src, "f06_02.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Probe", "missed"), 1);
    assert_eq!(read_res_u32(app.world(), "Probe", "hit"), 0);
}

#[test]
fn t1_f06_03_single_multiple_matches_returns_none() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_03;
use kalpa::prelude;

tag BossTag, ExtraTag;
resource Probe { ambiguous: u32 = 0, hit: u32 = 0 }

sys setup {
    spawn { BossTag, Transform {} };
    spawn { BossTag, ExtraTag, Transform {} };
}

sys check_boss(probe: &mut Probe) {
    let Some((_, _)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        probe.ambiguous += 1_u32;
        return;
    };
    probe.hit += 1_u32;
}
schedule Startup { setup }
schedule FixedUpdate { check_boss }
"#;
    load_kratu(&mut app, src, "f06_03.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Probe", "ambiguous"), 1);
    assert_eq!(read_res_u32(app.world(), "Probe", "hit"), 0);
}

#[test]
fn t1_f06_04_single_one_term_if_let_and_match() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_04;
use kalpa::prelude;

component Pos { x: f32 = 2.0 }
tag Dead;
resource Out { if_val: f32 = 0.0, match_hits: u32 = 0 }

sys setup {
    spawn { EntityName("hero"), Pos { x: 7.0 } };
    spawn { EntityName("dead"), Dead, Pos { x: 99.0 } };
}

sys inspect(out: &mut Out) {
    if let Some(p) = single(p: &Pos).named("hero") {
        out.if_val = p.x;
    }
    match single(e: Entity, p: &Pos).without<Dead>() {
        Some((_e, p)) => {
            if p.x > 0.0 {
                out.match_hits += 1_u32;
            }
        }
        None => {}
    }
}
schedule Startup { setup }
schedule FixedUpdate { inspect }
"#;
    load_kratu(&mut app, src, "f06_04.kratu");
    app.update();
    app.run_fixed();

    assert_approx_f32(
        read_res_f32(app.world(), "Out", "if_val"),
        7.0,
        "if_let single",
    );
    assert_eq!(read_res_u32(app.world(), "Out", "match_hits"), 1);
}

#[test]
fn t1_f06_05_single_wildcard_tuple_pattern() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_05;
use kalpa::prelude;

tag Hero;
resource Out { y: f32 = 0.0 }

sys setup {
    spawn { Hero, Transform { translation: vec3(0.0, 9.5, 0.0) } };
}

sys read_hero(out: &mut Out) {
    let Some((_, tf)) = single(e: Entity, tf: &Transform).with<Hero>() else {
        return;
    };
    out.y = tf.translation.y;
}
schedule Startup { setup }
schedule FixedUpdate { read_hero }
"#;
    load_kratu(&mut app, src, "f06_05.kratu");
    app.update();
    app.run_fixed();

    assert_approx_f32(read_res_f32(app.world(), "Out", "y"), 9.5, "hero.y");
}

#[test]
fn t1_f06_06_single_with_subsequent_query_and_entity_trigger() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_06;
use kalpa::prelude;

tag Boss, Bolt;
entity event Hit { dmg: f32 }
resource Stats { hits: u32 = 0 }

sys setup {
    spawn { EntityName("boss"), Boss, Transform { translation: vec3::ZERO } };
    spawn { EntityName("bolt"), Bolt, Transform { translation: vec3(0.5, 0.0, 0.0) } };
}

sys resolve {
    let Some((b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else {
        return;
    };
    query(e: Entity, tf: &Transform).with<Bolt>().for_each(|(e, tf)| {
        if length(tf.translation - b_tf.translation) < 1.5 {
            trigger(b_ent, Hit { dmg: 10.0 });
            despawn(e);
        }
    });
}

on Hit(ev, _target: Entity, stats: &mut Stats) {
    if ev.dmg > 0.0 {
        stats.hits += 1_u32;
    }
}
schedule Startup { setup }
schedule FixedUpdate { resolve }
"#;
    load_kratu(&mut app, src, "f06_06.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Stats", "hits"), 1);
    assert!(
        app.find_entity("bolt").is_none(),
        "colliding bolt should despawn"
    );
}

// --- F7: Compile-time `prefab` Templates + `..Name(args...)` (6 tests) ---

#[test]
fn t1_f07_01_prefab_basic_spawn_and_field_override() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_01;
use kalpa::prelude;

tag HomingTag;
component Proj require(Transform) { vel: vec3 = vec3::ZERO, dmg: f32 = 10.0, life: f32 = 1.5 }

prefab Projectile(pos: vec3, vel: vec3, dmg: f32) {
    Transform { translation: pos },
    Proj { vel: vel, dmg: dmg, life: 1.5 },
    SurfaceParams { unlit: 1_u8 },
}

sys setup {
    spawn {
        EntityName("salvo_bolt"),
        ..Projectile(vec3(1.0, 2.0, 3.0), vec3::X, 25.0),
        Proj { life: 4.0 },
        HomingTag,
    };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f07_01.kratu");
    app.update();

    let e = app.expect_entity("salvo_bolt");
    assert_approx_f32(app.translation(e).x, 1.0, "pos.x");
    assert_approx_f32(app.translation(e).z, 3.0, "pos.z");
    assert_approx_f32(
        read_comp_f32(app.world(), e, "Proj", "dmg"),
        25.0,
        "dmg from prefab",
    );
    assert_approx_f32(
        read_comp_f32(app.world(), e, "Proj", "life"),
        4.0,
        "life overridden",
    );
    assert_eq!(
        app.world()
            .get::<SurfaceParams>(e)
            .expect("SurfaceParams")
            .unlit,
        1
    );
}

#[test]
fn t1_f07_02_prefab_in_spawn_batch_and_query_spawn() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_02;
use kalpa::prelude;

tag Spawner;
component Proj require(Transform) { vel: vec3 = vec3::Z, dmg: f32 = 10.0 }

prefab Bolt(pos: vec3, dmg: f32) {
    Transform { translation: pos },
    Proj { vel: vec3::Z, dmg: dmg },
}

sys setup {
    spawn { Spawner, Transform { translation: vec3(0.0, 1.0, 0.0) } };
    spawn_batch(0_u32..4_u32, |i| {
        ..Bolt(vec3(i as f32, 0.0, 0.0), 10.0),
        EntityName("batch_bolt"),
    });
}

sys emit_once {
    query(tf: &Transform).with<Spawner>().spawn(|c| {
        ..Bolt(c.tf.translation, 20.0),
        EntityName("emitted_bolt"),
    });
}
schedule Startup { setup }
schedule FixedUpdate { once emit_once }
"#;
    load_kratu(&mut app, src, "f07_02.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(app.count_named("batch_bolt"), 4);
    let emitted = app.expect_entity("emitted_bolt");
    assert_approx_f32(
        read_comp_f32(app.world(), emitted, "Proj", "dmg"),
        20.0,
        "emitted dmg",
    );
}

#[test]
fn t1_f07_03_prefab_with_children_hierarchy() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_03;
use kalpa::prelude;

prefab Turret(pos: vec3) {
    EntityName("turret"),
    Transform { translation: pos },
    children [
        spawn {
            EntityName("barrel"),
            Transform { translation: vec3(0.0, 1.0, 0.0) },
        },
    ],
}

sys setup {
    spawn { ..Turret(vec3(5.0, 0.0, 0.0)) };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f07_03.kratu");
    app.update();

    let turret = app.expect_entity("turret");
    let barrel = app.expect_entity("barrel");
    assert_eq!(
        app.world().get::<ChildOf>(barrel).map(ChildOf::parent),
        Some(turret)
    );
    let gt = app
        .world()
        .get::<GlobalTransform>(barrel)
        .expect("GlobalTransform");
    assert_approx_f32(gt.translation().x, 5.0, "barrel global x");
    assert_approx_f32(gt.translation().y, 1.0, "barrel global y");
}

#[test]
fn t1_f07_04_prefab_nested_composition() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_04;
use kalpa::prelude;

tag BossTag;
component Health { cur: f32 = 100.0, max: f32 = 100.0 }

prefab BaseActor(hp: f32) {
    Health { cur: hp, max: hp },
    Transform {},
}

prefab BossActor(pos: vec3) {
    ..BaseActor(500.0),
    Transform { translation: pos },
    BossTag,
}

sys setup {
    spawn { EntityName("boss"), ..BossActor(vec3(0.0, 2.0, 0.0)) };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f07_04.kratu");
    app.update();

    let boss = app.expect_entity("boss");
    assert_approx_f32(app.translation(boss).y, 2.0, "boss y");
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "Health", "cur"),
        500.0,
        "nested hp",
    );
}

#[test]
fn t1_f07_05_prefab_zero_param_and_shorthand() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_05;
use kalpa::prelude;

component Info { code: u32 = 0 }

prefab Marker() {
    Info { code: 7_u32 },
}

prefab Mover(translation: vec3) {
    Transform { translation },
}

sys setup {
    spawn { EntityName("m"), ..Marker(), ..Mover(vec3(4.0, 0.0, 0.0)) };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f07_05.kratu");
    app.update();

    let e = app.expect_entity("m");
    assert_approx_f32(app.translation(e).x, 4.0, "mover x");
    assert_eq!(read_comp_u32(app.world(), e, "Info", "code"), 7);
}

#[test]
fn t1_f07_06_prefab_with_despawn_on_exit_and_fsm() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f07_06;
use kalpa::prelude;

state Match { @default Active, End }

fsm Ai for entity {
    @default Idle,
    Alert,
    transition Idle -> Alert when false;
}

prefab Raider(pos: vec3) {
    DespawnOnExit(Match::Active),
    Ai::Idle,
    Transform { translation: pos },
}

sys spawn_raiders {
    spawn { EntityName("raider_one"), ..Raider(vec3(2.0, 0.0, 0.0)) };
}

schedule OnEnter(Match::Active) { spawn_raiders }
schedule FixedUpdate { Ai }
"#;
    load_kratu(&mut app, src, "f07_06.kratu");
    app.update();

    let r = app.expect_entity("raider_one");
    assert_approx_f32(app.translation(r).x, 2.0, "raider x");
    assert_eq!(read_comp_u8(app.world(), r, "Ai", "state"), 0);

    transition_state(&mut app, "Match", "End");
    assert!(app.find_entity("raider_one").is_none());
}

// --- F8: Composable `when` Conditions (5 tests) ---

#[test]
fn t1_f08_01_when_logical_or_two_states() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_01;

state Match { @default Playing, Victory, Defeat }
resource Counter { end_ticks: u32 = 0 }

sys on_end(cnt: &mut Counter) {
    cnt.end_ticks += 1_u32;
}

schedule Update when in_state(Match::Victory) || in_state(Match::Defeat) {
    on_end,
}
"#;
    load_kratu(&mut app, src, "f08_01.kratu");
    app.update();
    assert_eq!(
        read_res_u32(app.world(), "Counter", "end_ticks"),
        0,
        "Playing"
    );

    transition_state(&mut app, "Match", "Victory");
    assert_eq!(
        read_res_u32(app.world(), "Counter", "end_ticks"),
        1,
        "Victory"
    );

    transition_state(&mut app, "Match", "Defeat");
    assert_eq!(
        read_res_u32(app.world(), "Counter", "end_ticks"),
        2,
        "Defeat"
    );
}

#[test]
fn t1_f08_02_when_logical_and_and_not() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_02;

state AppState { @default Menu, Playing }
state SubPause { @default Running, Paused }
resource Counter { ticks: u32 = 0 }

sys step(cnt: &mut Counter) {
    cnt.ticks += 1_u32;
}

schedule FixedUpdate when in_state(AppState::Playing) && !in_state(SubPause::Paused) {
    step,
}
"#;
    load_kratu(&mut app, src, "f08_02.kratu");
    app.update();
    app.run_fixed();
    assert_eq!(
        read_res_u32(app.world(), "Counter", "ticks"),
        0,
        "Menu+Running"
    );

    transition_state(&mut app, "AppState", "Playing");
    app.run_fixed();
    assert_eq!(
        read_res_u32(app.world(), "Counter", "ticks"),
        1,
        "Playing+Running"
    );

    transition_state(&mut app, "SubPause", "Paused");
    app.run_fixed();
    assert_eq!(
        read_res_u32(app.world(), "Counter", "ticks"),
        1,
        "Playing+Paused"
    );
}

#[test]
fn t1_f08_03_when_parenthesized_vs_operator_precedence() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_03;

state S { @default A, B, C }
state Mode { @default Free, Locked }
resource Out { paren_hits: u32 = 0, unparen_hits: u32 = 0 }

sys run_paren(out: &mut Out) { out.paren_hits += 1_u32; }
sys run_unparen(out: &mut Out) { out.unparen_hits += 1_u32; }

schedule FixedUpdate when (in_state(S::A) || in_state(S::B)) && !in_state(Mode::Locked) {
    run_paren,
}
schedule FixedUpdate when in_state(S::A) || !in_state(Mode::Locked) && in_state(S::B) {
    run_unparen,
}
"#;
    load_kratu(&mut app, src, "f08_03.kratu");
    app.update();

    // S::A + Mode::Locked -> (A || B) && !Locked is FALSE, whereas A || (!Locked && B) is TRUE!
    transition_state(&mut app, "Mode", "Locked");
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Out", "paren_hits"), 0);
    assert_eq!(read_res_u32(app.world(), "Out", "unparen_hits"), 1);
}

#[test]
fn t1_f08_04_when_nested_set_and_system_combining() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_04;

state A { @default Off, On }
state B { @default Idle, Ready, Bonus }
state C { @default Loud, Muted }
resource Out { a: u32 = 0, b: u32 = 0 }

sys tick_a(out: &mut Out) { out.a += 1_u32; }
sys tick_b(out: &mut Out) { out.b += 1_u32; }

schedule FixedUpdate when in_state(A::On) {
    set Logic when in_state(B::Ready) || in_state(B::Bonus) {
        tick_a,
        tick_b when !in_state(C::Muted),
    }
}
"#;
    load_kratu(&mut app, src, "f08_04.kratu");
    app.update();

    transition_state(&mut app, "A", "On");
    transition_state(&mut app, "B", "Bonus");
    transition_state(&mut app, "C", "Muted");
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Out", "a"), 1);
    assert_eq!(read_res_u32(app.world(), "Out", "b"), 0);
}

#[test]
fn t1_f08_05_when_single_in_state_fast_path_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_05;

state Match { @default Menu, Playing }
resource Out { ticks: u32 = 0 }

sys tick(out: &mut Out) { out.ticks += 1_u32; }

schedule FixedUpdate when in_state(Match::Playing) {
    tick,
}
"#;
    load_kratu(&mut app, src, "f08_05.kratu");
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Out", "ticks"), 0);

    transition_state(&mut app, "Match", "Playing");
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Out", "ticks"), 1);
}

// --- F9: `@immutable` Component Attribute (5 tests) ---

#[test]
fn t1_f09_01_immutable_component_spawn_and_read_query() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f09_01;
use kalpa::prelude;

@immutable component Stats { power: u32 = 10, crit: f32 = 0.25 }
resource Sum { power: u32 = 0, crit: f32 = 0.0 }

sys setup {
    spawn { EntityName("s1"), Stats { power: 25_u32 } };
}

sys read_stats(sum: &mut Sum) {
    query(s: &Stats).for_each(|c| {
        sum.power = c.s.power;
        sum.crit = c.s.crit;
    });
}
schedule Startup { setup }
schedule FixedUpdate { read_stats }
"#;
    load_kratu(&mut app, src, "f09_01.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Sum", "power"), 25);
    assert_approx_f32(
        read_res_f32(app.world(), "Sum", "crit"),
        0.25,
        "default crit",
    );
}

#[test]
fn t1_f09_02_immutable_component_insert_overwrite_and_remove() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f09_02;
use kalpa::prelude;

@immutable component Stats { power: u32 = 10 }
resource Obs { removed_cnt: u32 = 0 }

sys setup {
    spawn { EntityName("unit"), Stats { power: 10_u32 } };
}

sys cmds(input: &InputSnapshot) {
    if input.just_pressed(Key::U) {
        query(e: Entity).named("unit").for_each(|c| {
            insert(c.e, { Stats { power: 99_u32 } });
        });
    }
    if input.just_pressed(Key::R) {
        query(e: Entity).named("unit").for_each(|c| {
            remove<Stats>(c.e);
        });
    }
}

on remove<Stats>(_e: Entity, obs: &mut Obs) {
    obs.removed_cnt += 1_u32;
}

schedule Startup { setup }
schedule Update { cmds }
"#;
    load_kratu(&mut app, src, "f09_02.kratu");
    app.update();

    let u = app.expect_entity("unit");
    assert_eq!(read_comp_u32(app.world(), u, "Stats", "power"), 10);

    pulse_key(&mut app, KeyCode::KeyU);
    assert_eq!(read_comp_u32(app.world(), u, "Stats", "power"), 99);
    assert_eq!(
        read_res_u32(app.world(), "Obs", "removed_cnt"),
        0,
        "insert overwrite must not fire on remove"
    );

    pulse_key(&mut app, KeyCode::KeyR);
    assert_eq!(
        read_res_u32(app.world(), "Obs", "removed_cnt"),
        1,
        "remove<Stats> fires on remove"
    );
}

#[test]
fn t1_f09_03_immutable_component_with_sparse_no_pad_and_require() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f09_03;
use kalpa::prelude;

@immutable @sparse @no_pad component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}

sys setup {
    spawn { EntityName("card"), Card { id: 42_u32, cost: 3_u32 } };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f09_03.kratu");
    app.update();

    let card = app.expect_entity("card");
    assert!(
        app.world().get::<Transform>(card).is_some(),
        "require(Transform) satisfied"
    );
    assert_eq!(read_comp_u32(app.world(), card, "Card", "id"), 42);
}

#[test]
fn t1_f09_04_immutable_component_optional_read_and_single() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f09_04;

@immutable component Stats { power: u32 = 10 }
resource Out { p: u32 = 0, opt_cnt: u32 = 0 }

sys setup {
    spawn { Stats { power: 55_u32 } };
}

sys inspect(out: &mut Out) {
    out.opt_cnt = query(s: Option<&Stats>).filter(|c| c.s.is_some()).count() as u32;
    let Some(s) = single(s: &Stats) else {
        return;
    };
    out.p = s.power;
}
schedule Startup { setup }
schedule FixedUpdate { inspect }
"#;
    load_kratu(&mut app, src, "f09_04.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Out", "opt_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Out", "p"), 55);
}

#[test]
fn t1_f09_05_immutable_shared_multiple_borrows_and_pod_inspector() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f09_05;
use kalpa::prelude;

@immutable component Config { rate: u32 = 7 }
resource Out { sum: u32 = 0 }

sys setup {
    spawn { EntityName("cfg_ent"), Config { rate: 11_u32 } };
}

sys sum_both(out: &mut Out) {
    query(a: &Config, b: &Config).for_each(|c| {
        out.sum = c.a.rate + c.b.rate;
    });
}
schedule Startup { setup }
schedule FixedUpdate { sum_both }
"#;
    load_kratu(&mut app, src, "f09_05.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Out", "sum"), 22);
    let e = app.expect_entity("cfg_ent");
    assert_eq!(read_comp_u32(app.world(), e, "Config", "rate"), 11);
}

// --- F10: Self-Contained `fsm` Behavior (5 tests) ---

#[test]
fn t1_f10_01_fsm_tick_runs_per_state_every_frame() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_01;
use kalpa::prelude;

component Data { ticks: u32 = 0 }

fsm Mover for entity require(Transform) query(tf: &mut Transform, d: &mut Data) {
    @default Patrol {
        tick |(tf, d)| {
            tf.translation.x += 1.0;
            d.ticks += 1_u32;
        }
    },
    Idle,
    transition Patrol -> Idle when |(_, d)| d.ticks >= 3_u32;
}

sys setup {
    spawn { EntityName("patrol"), Mover::Patrol, Transform {}, Data {} };
    spawn { EntityName("idle"), Mover::Idle, Transform {}, Data {} };
}
schedule Startup { setup }
schedule FixedUpdate { Mover }
"#;
    load_kratu(&mut app, src, "f10_01.kratu");
    app.update();
    app.run_fixed();
    app.run_fixed();
    app.run_fixed();
    app.run_fixed();

    let p = app.expect_entity("patrol");
    let i = app.expect_entity("idle");
    assert_approx_f32(app.translation(p).x, 3.0, "patrol stopped at 3");
    assert_eq!(
        read_comp_u8(app.world(), p, "Mover", "state"),
        1,
        "patrol -> Idle"
    );
    assert_approx_f32(app.translation(i).x, 0.0, "idle untouched");
}

#[test]
fn t1_f10_02_fsm_on_enter_on_exit_do_execution_order() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_02;
use kalpa::prelude;

component Trace { seq: u32 = 0, go: bool = false }

fsm SeqFsm for entity query(log: &mut Trace) {
    @default StateA {
        tick |(log)| {
            log.seq = log.seq * 10_u32 + 1_u32;
        }
        on_exit |(log)| {
            log.seq = log.seq * 10_u32 + 2_u32;
        }
    },
    StateB {
        on_enter |(log)| {
            log.seq = log.seq * 10_u32 + 3_u32;
        }
        tick |(log)| {
            log.seq = log.seq * 10_u32 + 4_u32;
        }
    },
    transition StateA -> StateB
        when |(log)| log.go
        do |(log)| {
            log.seq = log.seq * 10_u32 + 9_u32;
        };
}

sys setup {
    spawn { EntityName("actor"), SeqFsm::StateA, Trace { seq: 0_u32, go: true } };
}
schedule Startup { setup }
schedule FixedUpdate { SeqFsm }
"#;
    load_kratu(&mut app, src, "f10_02.kratu");
    app.update();
    let e = app.expect_entity("actor");

    // Tick 1: StateA.tick (1) -> StateA.on_exit (12) -> state=B -> do (129) -> StateB.on_enter (1293).
    app.run_fixed();
    assert_eq!(read_comp_u32(app.world(), e, "Trace", "seq"), 1293);
    assert_eq!(read_comp_u8(app.world(), e, "SeqFsm", "state"), 1);

    // Tick 2: StateB.tick (12934).
    app.run_fixed();
    assert_eq!(read_comp_u32(app.world(), e, "Trace", "seq"), 12934);
}

#[test]
fn t1_f10_03_fsm_mixed_plain_and_self_contained_variants() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_03;
use kalpa::prelude;

component Brain { steps: u32 = 0, alert: bool = false, trigger_chase: bool = false }

fsm Ai for entity query(b: &mut Brain) {
    @default Idle,
    Chase {
        tick |c| {
            c.b.steps += 1_u32;
        }
    },
    Alert {
        on_enter |c| {
            c.b.alert = true;
        }
    },
    transition Idle -> Chase when |c| c.b.trigger_chase;
    transition Chase -> Alert when |c| c.b.steps >= 2_u32;
}

sys setup {
    spawn { EntityName("unit"), Ai::Idle, Brain { trigger_chase: true } };
}
schedule Startup { setup }
schedule FixedUpdate { Ai }
"#;
    load_kratu(&mut app, src, "f10_03.kratu");
    app.update();
    let u = app.expect_entity("unit");

    app.run_fixed(); // Idle -> Chase
    assert_eq!(read_comp_u8(app.world(), u, "Ai", "state"), 1);
    app.run_fixed(); // Chase.tick -> steps=1
    app.run_fixed(); // Chase.tick -> steps=2 -> Chase -> Alert (on_enter sets alert=true)
    assert_eq!(read_comp_u8(app.world(), u, "Ai", "state"), 2);
    assert!(read_comp_bool(app.world(), u, "Brain", "alert"));
}

#[test]
fn t1_f10_04_fsm_hooks_mixed_cursor_and_destructured() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_04;
use kalpa::prelude;

component Brain { ticks: u32 = 0, exited: bool = false }

fsm HybridAi for entity require(Transform) query(tf: &mut Transform, ai: &mut Brain) {
    @default Alpha {
        tick |(tf, ai)| {
            tf.translation.x += 1.0;
            ai.ticks += 1_u32;
        }
        on_exit |(_, ai)| {
            ai.exited = true;
        }
    },
    Beta {
        on_enter |c| {
            c.tf.translation.z = 5.0;
        }
    },
    transition Alpha -> Beta when |(_, ai)| ai.ticks >= 2_u32;
}

sys setup {
    spawn { EntityName("hyb"), HybridAi::Alpha, Transform {}, Brain {} };
}
schedule Startup { setup }
schedule FixedUpdate { HybridAi }
"#;
    load_kratu(&mut app, src, "f10_04.kratu");
    app.update();
    app.run_fixed();
    app.run_fixed();

    let e = app.expect_entity("hyb");
    assert!(read_comp_bool(app.world(), e, "Brain", "exited"));
    assert_approx_f32(app.translation(e).x, 2.0, "alpha ticks");
    assert_approx_f32(app.translation(e).z, 5.0, "beta on_enter z");
}

#[test]
fn t1_f10_05_fsm_hooks_emit_commands_trigger_send() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_05;
use kalpa::prelude;

tag Marked;
component Brain { ready: bool = false }
entity event Ping { v: f32 }
message Notice { code: u32 }
resource Res { hits: u32 = 0, msgs: u32 = 0 }

fsm Emitter for entity require(Transform) query(tf: &Transform, ai: &mut Brain) {
    @default Ready {
        tick |(_, ai)| { ai.ready = true; }
        on_exit |(tf, _)| {
            send(Notice { code: 7_u32 });
            let _x = tf.translation.x;
        }
    },
    Done {
        on_enter |c| {
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { v: 2.0 });
        }
    },
    transition Ready -> Done when |(_, ai)| ai.ready;
}

sys setup {
    spawn { EntityName("em"), Emitter::Ready, Transform {}, Brain {} };
}

sys read_msgs(res: &mut Res) {
    res.msgs += messages<Notice>().count() as u32;
}

on Ping(ev, _target: Entity, res: &mut Res) {
    if ev.v > 0.0 {
        res.hits += 1_u32;
    }
}
schedule Startup { setup }
schedule FixedUpdate { chain Loop { Emitter, read_msgs } }
"#;
    load_kratu(&mut app, src, "f10_05.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Res", "hits"), 1);
    assert_eq!(read_res_u32(app.world(), "Res", "msgs"), 1);
}

// --- F11: v0.1 Backward Compatibility Runtime (5 tests) ---

#[test]
fn t1_f11_01_v01_cube_kratu_executes_unchanged() {
    let mut app = TestApp::minimal();
    app.update();

    let cube_src = r#"
module sandbox::v01_compat;
extern resource FrameTime;
extern component Transform, SurfaceParams, SurfaceAssets, MeshSource, LightParams, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

tag Cube, Pillar;
component CubeMotion require(Transform) { euler: vec3 = vec3(0.0, 0.0, 0.0), active: bool = true }
resource SandboxConfig { orbit_speed: f32 = 1.4, pulse_amp: f32 = 0.28 }

sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
        SurfaceParams { base_color: vec4(0.18, 0.76, 1.0, 1.0), metallic: 0.35, roughness: 0.25 },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(1.8, 1.5, 1.8) },
                LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
            },
        ],
    };
}
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    query(m: &mut CubeMotion, tf: &mut Transform)
        .with<Cube>()
        .filter(|c| c.m.active)
        .update(|c| {
            c.tf.translation = vec3(cos(t * cfg.orbit_speed) * 0.75, 1.35 + sin(t * 2.6) * cfg.pulse_amp, sin(t * cfg.orbit_speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
        });
}
schedule Startup { setup_scene }
schedule FixedUpdate { orbit_cubes }
"#;
    load_kratu(&mut app, cube_src, "v01_compat.kratu");

    app.world_mut()
        .insert_resource(Time::<Fixed>::from_hz(60.0));
    app.update();
    app.run_fixed();

    let hero = app.expect_entity("hero_cube");
    let light = app.expect_entity("orbit_light");
    assert_eq!(
        app.world().get::<ChildOf>(light).map(ChildOf::parent),
        Some(hero)
    );
    assert!(app.world().get::<LightParams>(light).is_some());
}

#[test]
fn t1_f11_02_v01_cursor_closures_and_optional_qmark_ref() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f11_02;
extern component EntityName;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { EntityName("s1"), Hp { cur: 10.0 }, Shield { pts: 5.0 } };
    spawn { EntityName("s2"), Hp { cur: 10.0 } };
}

sys tick {
    query(hp: &mut Hp, sh: ?&mut Shield)
        .filter(|c| c.hp.cur > 0.0)
        .update(|c| {
            if let Some(s) = c.sh {
                s.pts -= 1.0;
            } else {
                c.hp.cur -= 2.0;
            }
        });
}
schedule Startup { setup }
schedule FixedUpdate { tick }
"#;
    load_kratu(&mut app, src, "f11_02.kratu");
    app.update();
    app.run_fixed();

    let s1 = app.expect_entity("s1");
    let s2 = app.expect_entity("s2");
    assert_approx_f32(
        read_comp_f32(app.world(), s1, "Shield", "pts"),
        4.0,
        "s1 shield",
    );
    assert_approx_f32(read_comp_f32(app.world(), s2, "Hp", "cur"), 8.0, "s2 hp");
}

#[test]
fn t1_f11_03_v01_repeat_and_dense_arrays_with_suffixes() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f11_03;
extern component ShaderUniforms, EntityName;

resource Stats { hits: u32 = 0 }

sys setup(stats: &mut Stats) {
    let count: u32 = 3_u32;
    let dense: [u32; 3] = [0_u32, 1_u32, 2_u32];
    spawn_batch(0_u32..count, |_i| {
        EntityName("item"),
        ShaderUniforms { params: [vec4::ZERO; 8] },
    });
    stats.hits += 1_u32 + dense[2];
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "f11_03.kratu");
    app.update();

    assert_eq!(app.count_named("item"), 3);
    assert_eq!(read_res_u32(app.world(), "Stats", "hits"), 3);
}

#[test]
fn t1_f11_04_v01_duplicated_when_schedules_and_plain_fsm() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f11_04;
extern component EntityName;

state Mode { @default A, B }
component Flag { ready: bool = true, ticks: u32 = 0 }

fsm PlainFsm for entity query(f: &mut Flag) {
    @default One,
    Two,
    transition One -> Two when |c| c.f.ready do |c| { c.f.ticks += 10_u32; };
}

sys setup {
    spawn { EntityName("pf"), PlainFsm::One, Flag {} };
}

sys count_ticks {
    query(f: &mut Flag).update(|c| { c.f.ticks += 1_u32; });
}

schedule Startup { setup }
schedule FixedUpdate when in_state(Mode::A) { count_ticks }
schedule FixedUpdate when in_state(Mode::B) { count_ticks }
schedule FixedUpdate { PlainFsm }
"#;
    load_kratu(&mut app, src, "f11_04.kratu");
    app.update();
    app.run_fixed();

    let e = app.expect_entity("pf");
    assert_eq!(read_comp_u8(app.world(), e, "PlainFsm", "state"), 1);
    assert_eq!(read_comp_u32(app.world(), e, "Flag", "ticks"), 11);
}

#[test]
fn t1_f11_05_v01_relations_observers_messages_and_children() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f11_05;
extern component Transform, EntityName;

tag Root, Child;
relation TargetOf;
entity event Ping { dmg: f32 }
message Feed { pts: i32 }
resource Total { pts: i32 = 0 }

sys setup {
    spawn {
        EntityName("parent"),
        Root,
        Transform { translation: vec3(1.0, 2.0, 3.0) },
        children [
            spawn {
                EntityName("child"),
                Child,
                Transform {},
            },
        ],
    };
}

on add<Child>(ent: Entity) {
    query(r: Entity).with<Root>().for_each(|c| {
        add_relation<TargetOf>(ent, c.r);
    });
}

on Ping(ev, _target: Entity, total: &mut Total) {
    total.pts += ev.dmg as i32;
}

sys process {
    query(e: Entity, rel: &TargetOf).for_each(|c| {
        query(tf: &Transform).entity(c.rel.target).for_each(|p| {
            if p.tf.translation.y > 0.0 {
                trigger(c.e, Ping { dmg: 3.0 });
                send(Feed { pts: 2 });
            }
        });
    });
}

sys tally(total: &mut Total) {
    total.pts += messages<Feed>().reduce(0, |acc, m| acc + m.pts);
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { process, tally } }
"#;
    load_kratu(&mut app, src, "f11_05.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_i32(app.world(), "Total", "pts"), 5);
}

// ============================================================================
// TIER 2: RUNTIME BOUNDARY, CORNER & NEGATIVE TESTS (5 tests)
// ============================================================================

#[test]
fn t2_f01_01_prelude_unknown_kalpa_submod_does_not_inject_in_runtime() {
    let mut app = TestApp::minimal();
    let bad = r#"
module rt::bad_submod;
use kalpa::nonexistent;
sys s { spawn { Transform {} }; }
schedule Startup { s }
"#;
    assert!(matches!(
        try_load_kratu(&mut app, bad, "bad_submod.kratu"),
        Err(KratuLoadError::Diagnostics(_))
    ));
}

#[test]
fn t2_f06_01_single_zero_and_multi_match_never_panic_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_b1;
use kalpa::prelude;

tag Target;
resource Log { some_hits: u32 = 0, else_hits: u32 = 0 }

sys probe(log: &mut Log) {
    let Some((_, _)) = single(e: Entity, tf: &Transform).with<Target>() else {
        log.else_hits += 1_u32;
        return;
    };
    log.some_hits += 1_u32;
}

sys spawn_one(input: &InputSnapshot) {
    if input.just_pressed(Key::Digit1) {
        spawn { EntityName("t"), Target, Transform {} };
    }
}
schedule Update { spawn_one }
schedule FixedUpdate { probe }
"#;
    load_kratu(&mut app, src, "f06_b1.kratu");
    app.update();

    // 0 matches -> else runs
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Log", "else_hits"), 1);
    assert_eq!(read_res_u32(app.world(), "Log", "some_hits"), 0);

    // 1 match -> Some runs
    pulse_key(&mut app, KeyCode::Digit1);
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Log", "some_hits"), 1);

    // 2 matches -> else runs (zero panic)
    pulse_key(&mut app, KeyCode::Digit1);
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Log", "else_hits"), 2);
    assert_eq!(read_res_u32(app.world(), "Log", "some_hits"), 1);
}

#[test]
fn t2_f06_02_single_returns_to_some_after_despawning_duplicate() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f06_b2;
use kalpa::prelude;

tag Target, DropExtra;
resource Log { found_x: f32 = 0.0, misses: u32 = 0 }

sys setup {
    spawn { EntityName("keep"), Target, Transform { translation: vec3(42.0, 0.0, 0.0) } };
    spawn { EntityName("extra"), Target, DropExtra, Transform { translation: vec3(99.0, 0.0, 0.0) } };
}

sys prune(input: &InputSnapshot) {
    if input.just_pressed(Key::X) {
        query(e: Entity).with<DropExtra>().despawn();
    }
}

sys check_target(log: &mut Log) {
    let Some(tf) = single(tf: &Transform).with<Target>() else {
        log.misses += 1_u32;
        return;
    };
    log.found_x = tf.translation.x;
}
schedule Startup { setup }
schedule Update { prune }
schedule FixedUpdate { check_target }
"#;
    load_kratu(&mut app, src, "f06_b2.kratu");
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Log", "misses"), 1);

    pulse_key(&mut app, KeyCode::KeyX);
    app.run_fixed();
    assert_approx_f32(
        read_res_f32(app.world(), "Log", "found_x"),
        42.0,
        "restored single",
    );
}

#[test]
fn t2_f08_01_when_impossible_contradiction_never_executes() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f08_b1;

state S { @default A, B }
resource Counter { n: u32 = 0 }
sys s(c: &mut Counter) { c.n += 1_u32; }
schedule FixedUpdate when in_state(S::A) && !in_state(S::A) { s }
"#;
    load_kratu(&mut app, src, "f08_b1.kratu");
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counter", "n"), 0);

    transition_state(&mut app, "S", "B");
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counter", "n"), 0);
}

#[test]
fn t2_f10_01_fsm_self_transition_runs_once_per_tick() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::f10_b1;
use kalpa::prelude;

component Counter { n: u32 = 0 }

fsm LoopFsm for entity query(c: &mut Counter) {
    @default Loop {
        on_exit |(c)| { c.n += 10_u32; }
        on_enter |(c)| { c.n += 100_u32; }
    },
    transition Loop -> Loop when |(c)| c.n < 5_u32;
}

sys setup {
    spawn { EntityName("looper"), LoopFsm::Loop, Counter { n: 0_u32 } };
}
schedule Startup { setup }
schedule FixedUpdate { LoopFsm }
"#;
    load_kratu(&mut app, src, "f10_b1.kratu");
    app.update();
    app.run_fixed();

    let e = app.expect_entity("looper");
    assert_eq!(read_comp_u32(app.world(), e, "Counter", "n"), 110);
}

// ============================================================================
// TIER 3: PAIRWISE CROSS-FEATURE RUNTIME TESTS (11 tests)
// ============================================================================

#[test]
fn t3_pair_01_f1_prelude_x_f3_sparse_array_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p01;
use kalpa::prelude;

sys setup {
    spawn {
        EntityName("shader_card"),
        ShaderUniforms { params: [0: vec4(1.0), 7: vec4(2.0), ..] },
    };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "p01.kratu");
    app.update();

    let e = app.expect_entity("shader_card");
    let uni = app
        .world()
        .get::<ShaderUniforms>(e)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][0], 1.0, "params[0]");
    assert_approx_f32(uni.params[3][0], 0.0, "params[3]");
    assert_approx_f32(uni.params[7][0], 2.0, "params[7]");
}

#[test]
fn t3_pair_02_f1_prelude_x_f7_prefab_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p02;
use kalpa::prelude;

state S { @default Play, End }

prefab Unit(p: vec3) {
    EntityName("u"),
    DespawnOnExit(S::Play),
    Transform { translation: p },
}

sys setup {
    spawn { ..Unit(vec3(1.0, 2.0, 3.0)) };
}
schedule OnEnter(S::Play) { setup }
"#;
    load_kratu(&mut app, src, "p02.kratu");
    app.update();

    let u = app.expect_entity("u");
    assert_approx_f32(app.translation(u).z, 3.0, "unit z");
    transition_state(&mut app, "S", "End");
    assert!(app.find_entity("u").is_none());
}

#[test]
fn t3_pair_04_f2_opt_mut_x_f5_destructured_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p04;
use kalpa::prelude;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { EntityName("a"), Hp {}, Shield {} };
    spawn { EntityName("b"), Hp {} };
}

sys tick {
    query(hp: &mut Hp, sh: Option<&mut Shield>)
        .filter(|(_, sh)| sh.is_some())
        .update(|(hp, sh)| {
            if let Some(s) = sh {
                s.pts -= 1.0;
            }
            hp.cur += 0.5;
        });
}
schedule Startup { setup }
schedule FixedUpdate { tick }
"#;
    load_kratu(&mut app, src, "p04.kratu");
    app.update();
    app.run_fixed();

    let a = app.expect_entity("a");
    let b = app.expect_entity("b");
    assert_approx_f32(
        read_comp_f32(app.world(), a, "Shield", "pts"),
        4.0,
        "a shield",
    );
    assert_approx_f32(read_comp_f32(app.world(), a, "Hp", "cur"), 10.5, "a hp");
    assert_approx_f32(read_comp_f32(app.world(), b, "Hp", "cur"), 10.0, "b hp");
}

#[test]
fn t3_pair_05_f2_opt_x_f10_fsm_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p05;
use kalpa::prelude;

@sparse component Shield { pts: f32 = 10.0 }
component BossData { exposed_ticks: u32 = 0 }

fsm Boss for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, bd: &mut BossData) {
    @default Guarded {
        tick |(tf, sh, _)| {
            if sh.is_some() {
                tf.translation.y = 1.0;
            }
        }
    },
    Exposed {
        on_enter |(tf, _, _)| { tf.translation.y = 0.0; }
        tick |(_, _, bd)| { bd.exposed_ticks += 1; }
    },
    transition Guarded -> Exposed when |(_, sh, _)| sh.is_none();
}

sys setup {
    spawn { EntityName("boss"), Boss::Guarded, Transform {}, Shield {}, BossData {} };
}
sys break_shield(input: &InputSnapshot) {
    if input.just_pressed(Key::B) {
        query(e: Entity).named("boss").for_each(|(e)| { remove<Shield>(e); });
    }
}
schedule Startup { setup }
schedule Update { break_shield }
schedule FixedUpdate { Boss }
"#;
    load_kratu(&mut app, src, "p05.kratu");
    app.update();
    app.run_fixed();
    let boss = app.expect_entity("boss");
    assert_approx_f32(app.translation(boss).y, 1.0, "guarded y");

    pulse_key(&mut app, KeyCode::KeyB);
    app.run_fixed();
    assert_approx_f32(app.translation(boss).y, 0.0, "exposed y");
    assert_eq!(
        read_comp_u32(app.world(), boss, "BossData", "exposed_ticks"),
        0
    );
    app.run_fixed();
    assert_eq!(
        read_comp_u32(app.world(), boss, "BossData", "exposed_ticks"),
        1
    );
}

#[test]
fn t3_pair_06_f3_sparse_array_x_f4_int_inference_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p06;

component Buf { lanes: [u8; 4] = [1: 255, ..] }
resource Sum { total: u32 = 0 }

sys setup { spawn { Buf {} }; }
sys read_buf(sum: &mut Sum) {
    let vals: [u32; 4] = [0: 10, 3: 40, ..];
    query(b: &Buf).for_each(|c| {
        sum.total = vals[0] + vals[3] + (c.b.lanes[1] as u32);
    });
}
schedule Startup { setup }
schedule FixedUpdate { read_buf }
"#;
    load_kratu(&mut app, src, "p06.kratu");
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Sum", "total"), 305);
}

#[test]
fn t3_pair_07_f3_sparse_array_x_f7_prefab_override_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p07;
use kalpa::prelude;

prefab FxCube(c: vec4) {
    ShaderUniforms { params: [0: c, 3: vec4::ONE, ..] },
}

sys setup {
    spawn {
        EntityName("fx"),
        ..FxCube(vec4(1.0, 0.0, 0.0, 1.0)),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    };
}
schedule Startup { setup }
"#;
    load_kratu(&mut app, src, "p07.kratu");
    app.update();

    let fx = app.expect_entity("fx");
    let uni = app
        .world()
        .get::<ShaderUniforms>(fx)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][1], 1.0, "overridden lane 0 green");
    assert_approx_f32(uni.params[3][0], 1.0, "preserved lane 3 from prefab");
}

#[test]
fn t3_pair_11_f5_destructured_x_f6_single_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p11;
use kalpa::prelude;

tag Boss, Proj;
resource Hits { n: u32 = 0 }

sys setup {
    spawn { EntityName("boss"), Boss, Transform { translation: vec3::ZERO } };
    spawn { EntityName("p1"), Proj, Transform { translation: vec3(0.2, 0.0, 0.0) } };
    spawn { EntityName("p2"), Proj, Transform { translation: vec3(5.0, 0.0, 0.0) } };
}

sys collide(hits: &mut Hits) {
    let Some((_, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else {
        return;
    };
    query(e: Entity, tf: &Transform).with<Proj>().for_each(|(e, tf)| {
        if length(tf.translation - b_tf.translation) < 1.0 {
            hits.n += 1;
            despawn(e);
        }
    });
}
schedule Startup { setup }
schedule FixedUpdate { collide }
"#;
    load_kratu(&mut app, src, "p11.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "Hits", "n"), 1);
    assert!(app.find_entity("p1").is_none());
    assert!(app.find_entity("p2").is_some());
}

#[test]
fn t3_pair_12_f5_destructured_x_f9_immutable_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p12;
use kalpa::prelude;

@immutable component Config { rate: f32 = 2.5 }

sys setup { spawn { EntityName("mover"), Config {}, Transform {} }; }
sys step {
    query(cfg: &Config, tf: &mut Transform).update(|(cfg, tf)| {
        tf.translation.x += cfg.rate;
    });
}
schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    load_kratu(&mut app, src, "p12.kratu");
    app.update();
    app.run_fixed();
    let e = app.expect_entity("mover");
    assert_approx_f32(app.translation(e).x, 2.5, "immutable config rate");
}

#[test]
fn t3_pair_18_f7_prefab_x_f10_fsm_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p18;
use kalpa::prelude;

component BotData { steps: u32 = 0 }

fsm BotFsm for entity require(Transform) query(tf: &mut Transform, d: &mut BotData) {
    @default Patrol {
        tick |(tf, d)| {
            tf.translation.x += 1.0;
            d.steps += 1;
        }
    },
    Stop,
    transition Patrol -> Stop when |(_, d)| d.steps >= 3;
}

prefab Bot(pos: vec3) {
    EntityName("bot"),
    Transform { translation: pos },
    BotFsm::Patrol,
    BotData {},
}

sys setup {
    spawn_batch(0..3, |i| { ..Bot(vec3(i as f32, 0.0, 0.0)) });
}
schedule Startup { setup }
schedule FixedUpdate { BotFsm }
"#;
    load_kratu(&mut app, src, "p18.kratu");
    app.update();
    app.run_fixed();
    app.run_fixed();
    app.run_fixed();

    assert_eq!(app.count_named("bot"), 3);
    let mut q = app.world_mut().query::<&Transform>();
    let xs: Vec<f32> = q.iter(app.world()).map(|t| t.translation.x).collect();
    assert!(xs.contains(&3.0) && xs.contains(&4.0) && xs.contains(&5.0));
}

#[test]
fn t3_pair_19_f8_when_x_f10_fsm_runtime() {
    let mut app = TestApp::minimal();
    let src = r#"
module rt::p19;
use kalpa::prelude;

state Game { @default Menu, Play }
state Sub { @default Live, Cutscene }
component Boss { rage: u32 = 0 }

fsm BossFsm for entity query(b: &mut Boss) {
    @default Calm {
        tick |(b)| { b.rage += 1; }
    },
    Enraged,
    transition Calm -> Enraged when |(b)| b.rage >= 2;
}

sys setup { spawn { EntityName("boss"), BossFsm::Calm, Boss {} }; }
schedule Startup { setup }
schedule FixedUpdate when in_state(Game::Play) && !in_state(Sub::Cutscene) {
    BossFsm,
}
"#;
    load_kratu(&mut app, src, "p19.kratu");
    app.update();
    let boss = app.expect_entity("boss");

    app.run_fixed(); // Menu + Live -> gated off
    assert_eq!(read_comp_u32(app.world(), boss, "Boss", "rage"), 0);

    transition_state(&mut app, "Game", "Play");
    app.run_fixed(); // Play + Live -> rage = 1
    assert_eq!(read_comp_u32(app.world(), boss, "Boss", "rage"), 1);

    transition_state(&mut app, "Sub", "Cutscene");
    app.run_fixed(); // Play + Cutscene -> gated off
    assert_eq!(read_comp_u32(app.world(), boss, "Boss", "rage"), 1);

    transition_state(&mut app, "Sub", "Live");
    app.run_fixed(); // Play + Live -> rage = 2 -> Enraged
    assert_eq!(read_comp_u8(app.world(), boss, "BossFsm", "state"), 1);
}

#[test]
fn t3_pair_21_hot_reload_in_place_and_lkg_rollback_on_v02_errors() {
    let tmp = TempAssetDir::new("v02_hot_reload_lkg");
    let v1 = r#"
module rt::p21;
use kalpa::prelude;

@immutable component Speed { v: f32 = 1.0 }
prefab Mover(x: f32) {
    EntityName("mover"),
    Transform { translation: vec3(x, 0.0, 0.0) },
    Speed { v: 1.0 },
}

sys setup { spawn { ..Mover(0.0) }; }
sys step {
    query(tf: &mut Transform, sp: &Speed).update(|(tf, sp)| {
        tf.translation.x += sp.v;
    });
}
schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    tmp.write("main.kratu", v1);

    let mut app = TestApp::with_asset_dir(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let h = server.load::<KalpaModuleAsset>("main.kratu");

    spin_until(&mut app, |w| {
        w.resource::<KratuAssetRegistry>()
            .mod_id_for(h.id())
            .is_some()
    });
    let mod1 = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(h.id())
        .expect("mod1");

    app.run_fixed();
    let mover = app.expect_entity("mover");
    assert_approx_f32(app.translation(mover).x, 1.0, "v1 step");

    // In-place swap with changed step delta (+5.0)
    let v2 = v1.replace(
        "tf.translation.x += sp.v;",
        "tf.translation.x += sp.v * 5.0;",
    );
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&h)
        .expect("asset mut")
        .source = v2;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: h.id() });
    app.update();
    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(h.id()),
        Some(mod1),
        "unchanged topology should hot-swap in-place"
    );

    app.run_fixed();
    assert_approx_f32(app.translation(mover).x, 6.0, "v2 step");

    // Inject F9 error (&mut on @immutable) -> must roll back to LKG!
    let broken_imm = v1.replace("sp: &Speed", "sp: &mut Speed");
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&h)
        .expect("asset mut")
        .source = broken_imm;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: h.id() });
    app.update();
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    app.run_fixed();
    assert_approx_f32(
        app.translation(mover).x,
        11.0,
        "LKG keeps running after F9 error",
    );
}

// ============================================================================
// TIER 4: REALISTIC REAL-WORLD APPLICATION SCENARIOS (All 6 Scenarios)
// ============================================================================

#[test]
fn t4_app_01_boss_arena_runtime() {
    let mut app = TestApp::minimal();
    let src = r##"
@meta(title: "V0.2 Boss Arena", color: "#f97316")
module v02::boss_arena;
use kalpa::prelude;

state Match { @default Fighting, Victory, Defeat }
substate BossPhase of Match::Fighting { @default PhaseOne, Enraged }

tag Player, Boss, Minion, Bolt;
relation TargetOf;

component Health { cur: f32 = 100.0, max: f32 = 100.0 }
@sparse component Shield { pts: f32 = 30.0 }
component BossBrain { timer: f32 = 1.0 }
component Proj require(Transform) { vel: vec3 = vec3::ZERO, dmg: f32 = 22.0, friendly: bool = true, life: f32 = 2.0 }
resource ArenaStats { score: i32 = 0, hits: u32 = 0, restarts: u32 = 0 }

entity event Hit { dmg: f32 }
message Feed { pts: i32 }

prefab Projectile(pos: vec3, vel: vec3, dmg: f32, friendly: bool) {
    DespawnOnExit(Match::Fighting),
    Transform { translation: pos },
    Proj { vel: vel, dmg: dmg, friendly: friendly, life: 1.5 },
    SurfaceParams { base_color: vec4(0.25, 0.95, 1.0, 1.0), unlit: 1 },
}

fsm BossAi for entity require(Transform, Health) query(tf: &Transform, ai: &mut BossBrain, sh: Option<&Shield>, hp: &Health) {
    @default Orbiting {
        tick |(tf, ai, _, _)| {
            ai.timer -= 0.1;
            let _x = tf.translation.x;
        }
    },
    Staggered {
        on_enter |(_, ai, _, _)| { ai.timer = 1.0; }
        tick |(_, ai, _, _)| { ai.timer -= 0.1; }
    },
    transition Orbiting -> Staggered when |(_, _, sh, _)| sh.is_none();
    transition Staggered -> Orbiting when |(_, ai, _, hp)| ai.timer <= 0.0 && hp.cur > 0.0;
}

sys spawn_arena {
    spawn {
        EntityName("player"),
        DespawnOnExit(Match::Fighting),
        Player,
        Health { cur: 100.0, max: 100.0 },
        Transform { translation: vec3(0.0, 1.0, -3.2) },
    };
    spawn {
        EntityName("boss"),
        DespawnOnExit(Match::Fighting),
        Boss,
        BossAi::Orbiting,
        BossBrain {},
        Health { cur: 60.0, max: 60.0 },
        Shield { pts: 20.0 },
        Transform { translation: vec3(0.0, 1.0, -4.0) },
        ShaderUniforms { params: [0: vec4(1.0, 0.4, 0.2, 1.0), ..] },
        SurfaceAssets { frag_shader: "shaders/toon_rim.wesl", tex_paths: [0: "textures/boss.png", ..] },
        children [
            spawn {
                EntityName("boss_light"),
                Transform { translation: vec3(0.0, 2.0, 0.0) },
                LightParams { intensity: 50000.0 },
            },
        ],
    };
}

sys spawn_minions {
    let count: u32 = 3;
    spawn_batch(0..count, |i| {
        EntityName("minion"),
        DespawnOnExit(Match::Fighting),
        Minion,
        Health { cur: 30.0, max: 30.0 },
        Transform { translation: vec3((i as f32 - 1.0) * 3.0, 1.0, -6.0) },
    });
}

on add<Bolt>(bolt: Entity) {
    let Some((boss_e, _)) = single(e: Entity, tf: &Transform).with<Boss>() else { return; };
    add_relation<TargetOf>(bolt, boss_e);
}

on remove<Shield>(_target: Entity) {
    send(Feed { pts: 50 });
}

on Hit(ev, target: Entity, stats: &mut ArenaStats) {
    let mut dmg = ev.dmg;
    query(hp: &mut Health, sh: ?&mut Shield).entity(target).update(|(hp, sh)| {
        if let Some(s) = sh {
            let absorbed = min(s.pts, dmg);
            s.pts -= absorbed;
            dmg -= absorbed;
            if s.pts <= 0.0 {
                remove<Shield>(target);
            }
        }
        if dmg > 0.0 {
            hp.cur = max(0.0, hp.cur - dmg);
            if hp.cur <= hp.max * 0.5 && hp.cur > 0.0 {
                set_state(BossPhase::Enraged);
            }
            if hp.cur <= 0.0 {
                set_state(Match::Victory);
            }
        }
    });
    stats.hits += 1;
}

sys fire_salvo(input: &InputSnapshot) {
    let Some((_, p_tf)) = single(e: Entity, tf: &Transform).with<Player>() else { return; };
    if input.just_pressed(Key::J) {
        spawn {
            EntityName("bolt"),
            Bolt,
            ..Projectile(p_tf.translation, vec3(0.0, 0.0, -20.0), 40.0, true),
            Proj { life: 2.8 },
        };
    }
}

sys move_and_hit {
    let Some((b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else { return; };
    query(e: Entity, tf: &mut Transform, p: &mut Proj).update(|(e, tf, p)| {
        tf.translation += p.vel * 0.05;
        p.life -= 0.05;
        if p.friendly && length(tf.translation - b_tf.translation) < 1.5 {
            trigger(b_ent, Hit { dmg: p.dmg });
            send(Feed { pts: 25 });
            despawn(e);
        } else if p.life <= 0.0 {
            despawn(e);
        }
    });
}

sys tally_feed(stats: &mut ArenaStats) {
    stats.score += messages<Feed>().reduce(0, |acc, m| acc + m.pts);
}

sys restart_match(input: &InputSnapshot, stats: &mut ArenaStats) {
    if input.just_pressed(Key::Enter) {
        stats.restarts += 1;
        set_state(Match::Fighting);
    }
}

schedule OnEnter(Match::Fighting) { spawn_arena }
schedule OnEnter(BossPhase::Enraged) { spawn_minions }
schedule Update when in_state(Match::Victory) || in_state(Match::Defeat) { restart_match }
schedule FixedUpdate when in_state(BossPhase::PhaseOne) || in_state(BossPhase::Enraged) {
    chain Loop { fire_salvo, move_and_hit, BossAi, tally_feed }
}
"##;
    load_kratu(&mut app, src, "boss_arena.kratu");
    app.update();

    let boss = app.expect_entity("boss");
    let light = app.expect_entity("boss_light");
    assert_eq!(
        app.world().get::<ChildOf>(light).map(ChildOf::parent),
        Some(boss)
    );
    assert_eq!(
        read_comp_u8(app.world(), boss, "BossAi", "state"),
        0,
        "Orbiting"
    );

    // Shot 1: fires 40 dmg -> breaks 20 Shield (on remove -> +50 pts) + 20 HP -> 40 HP (not yet <=30) -> Staggered
    pulse_key(&mut app, KeyCode::KeyJ);
    app.run_fixed();
    app.update();
    assert_eq!(
        read_comp_u8(app.world(), boss, "BossAi", "state"),
        1,
        "Staggered"
    );
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "BossBrain", "timer"),
        1.0,
        "Staggered on_enter timer",
    );
    assert_eq!(read_res_u32(app.world(), "ArenaStats", "hits"), 1);

    // Follow-up fixed tick runs Staggered.tick (decrementing timer 1.0 -> 0.9)
    app.run_fixed();
    assert_approx_f32(
        read_comp_f32(app.world(), boss, "BossBrain", "timer"),
        0.9,
        "Staggered tick decrements timer",
    );

    // Shot 2: fires 40 dmg -> 40 -> 0 HP -> Victory
    pulse_key(&mut app, KeyCode::KeyJ);
    app.run_fixed();
    app.update();
    let (_, victory_idx) = state_variant_handle(app.world(), "Match", "Victory");
    let (match_h, _) = state_variant_handle(app.world(), "Match", "Fighting");
    assert_eq!(
        app.world()
            .resource::<DynamicStates>()
            .current_variant(match_h),
        Some(victory_idx)
    );

    // Press Enter under Victory || Defeat to restart cleanly
    pulse_key(&mut app, KeyCode::Enter);
    app.update();
    assert_eq!(read_res_u32(app.world(), "ArenaStats", "restarts"), 1);
    assert!(app.find_entity("boss").is_some(), "arena respawned");
}

#[test]
fn t4_app_02_tower_defense_runtime() {
    let mut app = TestApp::minimal();
    let src = r##"
@meta(title: "V0.2 Tower Defense", color: "#22c55e")
module v02::tower_defense;
use kalpa::prelude;

state TdMatch { @default Active, Defeat }
tag TowerTag, CreepTag, NexusTag;

const WAVE_SCALE: [f32; 4] = [0: 1.5, 2: 3.0, ..];

@immutable component TowerSpec { range: f32 = 5.0, dmg: f32 = 12.0, tier: u8 = 1 }
component TowerCd { remaining: f32 = 0.0 }
component CreepHp { hp: f32 = 30.0, slow_timer: f32 = 0.0 }
component Nexus { hp: f32 = 20.0 }
resource TdStats { wave: u32 = 0, kills: u32 = 0 }
resource ActiveVolley { active: bool = false, pos: vec3 = vec3::ZERO, range: f32 = 0.0, dmg: f32 = 0.0 }

fsm CreepFsm for entity require(Transform) query(tf: &mut Transform, hp: &mut CreepHp) {
    @default Marching {
        tick |(tf, _)| { tf.translation.x += 1.0; }
    },
    Slowed {
        on_enter |(_, hp)| { hp.slow_timer = 2.0; }
        tick |(tf, hp)| {
            tf.translation.x += 0.4;
            hp.slow_timer -= 0.5;
        }
        on_exit |(_, hp)| { hp.slow_timer = 0.0; }
    },
    ReachedGoal,
    transition Marching -> Slowed when |(_, hp)| hp.slow_timer > 0.0;
    transition Slowed -> Marching when |(_, hp)| hp.slow_timer <= 0.0;
    transition Marching -> ReachedGoal when |(tf, _)| tf.translation.x >= 10.0;
}

prefab Tower(pos: vec3, tier: u8) {
    DespawnOnExit(TdMatch::Active),
    TowerTag,
    Transform { translation: pos },
    TowerSpec { range: 6.0, dmg: 25.0 * (tier as f32), tier: tier },
    TowerCd {},
    children [
        spawn {
            Transform { translation: vec3(0.0, 1.5, 0.0) },
            LightParams { intensity: 40000.0 },
        },
    ],
}

prefab Creep(pos: vec3, hp: f32) {
    DespawnOnExit(TdMatch::Active),
    CreepTag,
    CreepFsm::Marching,
    Transform { translation: pos },
    CreepHp { hp: hp },
}

sys setup_board(stats: &mut TdStats) {
    spawn { EntityName("nexus"), DespawnOnExit(TdMatch::Active), NexusTag, Nexus { hp: 20.0 }, Transform { translation: vec3(10.0, 0.0, 0.0) } };
    spawn { EntityName("tower_0"), ..Tower(vec3(2.0, 0.0, 0.0), 1) };
    let count: u32 = 3;
    let hp_mul = WAVE_SCALE[stats.wave as usize];
    spawn_batch(0..count, |i| { EntityName("creep"), ..Creep(vec3(-(i as f32), 0.0, 0.0), 30.0 * hp_mul) });
}

sys upgrade_towers(input: &InputSnapshot) {
    if input.just_pressed(Key::U) {
        query(e: Entity, spec: &TowerSpec).with<TowerTag>().for_each(|(e, spec)| {
            if spec.tier == 1 {
                insert(e, { TowerSpec { range: spec.range + 2.0, dmg: spec.dmg * 2.0, tier: 2 } });
            }
        });
    }
}

sys towers_fire(volley: &mut ActiveVolley) {
    volley.active = false;
    query(tf: &Transform, spec: &TowerSpec, cd: &mut TowerCd).with<TowerTag>().update(|(tf, spec, cd)| {
        if cd.remaining > 0.0 {
            cd.remaining -= 0.5;
        } else if !volley.active {
            volley.active = true;
            volley.pos = tf.translation;
            volley.range = spec.range;
            volley.dmg = spec.dmg;
            cd.remaining = 1.0;
        }
    });
}

sys apply_volley(volley: &ActiveVolley, stats: &mut TdStats) {
    if !volley.active {
        return;
    }
    query(ce: Entity, ctf: &Transform, chp: &mut CreepHp).with<CreepTag>().update(|(ce, ctf, chp)| {
        if length(ctf.translation - volley.pos) <= volley.range {
            chp.hp -= volley.dmg;
            if chp.hp <= 0.0 {
                stats.kills += 1;
                despawn(ce);
            }
        }
    });
}

sys check_nexus {
    let Some(nex) = single(n: &Nexus).with<NexusTag>() else { return; };
    if nex.hp <= 0.0 {
        set_state(TdMatch::Defeat);
    }
}

schedule OnEnter(TdMatch::Active) { setup_board }
schedule Update when in_state(TdMatch::Active) { upgrade_towers }
schedule FixedUpdate when in_state(TdMatch::Active) {
    chain Loop {
        CreepFsm,
        towers_fire,
        apply_volley,
        check_nexus,
    }
}
"##;
    load_kratu(&mut app, src, "tower_defense.kratu");
    app.update();

    let t0 = app.expect_entity("tower_0");
    assert_eq!(read_comp_u8(app.world(), t0, "TowerSpec", "tier"), 1);

    // Upgrade tower via insert on @immutable component
    pulse_key(&mut app, KeyCode::KeyU);
    assert_eq!(read_comp_u8(app.world(), t0, "TowerSpec", "tier"), 2);
    assert_approx_f32(
        read_comp_f32(app.world(), t0, "TowerSpec", "dmg"),
        50.0,
        "upgraded dmg",
    );

    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "TdStats", "kills"), 3);
    assert_eq!(app.count_named("creep"), 0);

    transition_state(&mut app, "TdMatch", "Defeat");
    assert!(
        app.find_entity("tower_0").is_none(),
        "DespawnOnExit cleanup"
    );
}

#[test]
fn t4_app_03_shader_grid_lab_runtime() {
    let mut app = TestApp::minimal();
    let src = r##"
@meta(title: "V0.2 Shader Grid Lab", color: "#a855f7")
module v02::shader_grid_lab;
use kalpa::prelude;

state LabMode { @default Live, Static }
state PauseState { @default Running, Paused }

tag GridTile;
@immutable component GridCoord { col: u8 = 0, row: u8 = 0 }
component TilePhase { phase: f32 = 0.0 }
resource LabStats { uniform_tiles: u32 = 0, plain_tiles: u32 = 0, ticks: u32 = 0 }

sys spawn_grid {
    spawn_batch(0..8, |i| {
        EntityName("tile_uni"),
        GridTile,
        GridCoord { col: (i % 4) as u8, row: (i / 4) as u8 },
        TilePhase { phase: (i as f32) * 0.2 + 0.5 },
        Transform { translation: vec3((i % 4) as f32, 0.0, (i / 4) as f32) },
        ShaderUniforms { params: [0: vec4(1.0, 0.0, 0.0, 1.0), 4: vec4(0.0, 1.0, 0.0, 1.0), ..] },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl", tex_paths: [0: "tiles/a.png", ..] },
    });
    spawn_batch(0..8, |i| {
        EntityName("tile_plain"),
        GridTile,
        GridCoord { col: (i % 4) as u8, row: ((i / 4) + 2) as u8 },
        TilePhase { phase: (i as f32) * 0.1 + 0.3 },
        Transform { translation: vec3((i % 4) as f32, 0.0, ((i / 4) + 2) as f32) },
    });
}

@par
sys animate_tiles(time: &FrameTime) {
    let t = time.elapsed as f32;
    query(coord: &GridCoord, ph: &TilePhase, tf: &mut Transform, uni: Option<&mut ShaderUniforms>)
        .with<GridTile>()
        .update(|(coord, ph, tf, uni)| {
            tf.translation.y = sin(t + ph.phase + (coord.col as f32) * 0.2);
            if let Some(u) = uni {
                u.params[0] = vec4(t, ph.phase, coord.row as f32, 1.0);
            }
        });
}

sys count_variants(stats: &mut LabStats) {
    stats.uniform_tiles = query(u: Option<&ShaderUniforms>).with<GridTile>().filter(|(u)| u.is_some()).count() as u32;
    stats.plain_tiles = query(u: Option<&ShaderUniforms>).with<GridTile>().filter(|(u)| u.is_none()).count() as u32;
    stats.ticks += 1;
}

schedule Startup { spawn_grid }
schedule FixedUpdate when in_state(LabMode::Live) && !in_state(PauseState::Paused) {
    animate_tiles,
    count_variants,
}
"##;
    load_kratu(&mut app, src, "shader_grid_lab.kratu");
    app.update();
    app.run_fixed();

    assert_eq!(read_res_u32(app.world(), "LabStats", "uniform_tiles"), 8);
    assert_eq!(read_res_u32(app.world(), "LabStats", "plain_tiles"), 8);
    assert_eq!(read_res_u32(app.world(), "LabStats", "ticks"), 1);

    let tu = app.expect_entity("tile_uni");
    let uni = app
        .world()
        .get::<ShaderUniforms>(tu)
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[4][1], 1.0, "sparse params[4].y preserved");

    transition_state(&mut app, "PauseState", "Paused");
    app.run_fixed();
    assert_eq!(
        read_res_u32(app.world(), "LabStats", "ticks"),
        1,
        "paused must skip"
    );
}

#[test]
fn t4_app_04_squad_tactics_runtime() {
    let mut app = TestApp::minimal();
    let src = r##"
@meta(title: "V0.2 Squad Tactics", color: "#38bdf8")
module v02::squad_tactics;
use kalpa::prelude;

state Turn { @default Player, Reaction, Enemy }
state Overlay { @default None, Modal }

tag CursorTag, SquadTag;
component UnitStats { hp: i32 = 10, ap: u8 = 2, move_done: bool = false }
@sparse component Buff { bonus: i32 = 5 }
resource TacticsState { total_hp: i32 = 0, cursor_reads: u32 = 0, exit_events: u32 = 0 }
message TurnEvent { code: u8 = 1 }

fsm UnitState for entity require(Transform, UnitStats) query(tf: &mut Transform, st: &mut UnitStats) {
    @default Ready {
        tick |(tf, _)| { tf.translation.y = 0.0; }
    },
    Moving {
        on_enter |(tf, _)| { tf.translation.y = 0.5; }
        tick |(tf, st)| {
            tf.translation.x += 1.0;
            st.move_done = true;
        }
        on_exit |(_, st)| {
            if st.ap > 0 { st.ap -= 1; }
            send(TurnEvent { code: 2 });
        }
    },
    Exhausted {
        on_enter |(tf, _)| { tf.translation.y = 0.1; }
    },
    transition Ready -> Moving when |(_, st)| st.ap > 0 && !st.move_done;
    transition Moving -> Exhausted when |(_, st)| st.move_done;
}

prefab SquadMember(pos: vec3, hp: i32) {
    SquadTag,
    UnitState::Ready,
    Transform { translation: pos },
    UnitStats { hp: hp, ap: 2 },
}

prefab SquadLeader(pos: vec3) {
    ..SquadMember(pos, 25),
    Buff { bonus: 10 },
}

sys setup {
    spawn { EntityName("cursor"), CursorTag, Transform { translation: vec3(1.0, 0.0, 0.0) } };
    spawn { EntityName("leader"), ..SquadLeader(vec3::ZERO) };
    spawn { EntityName("member"), ..SquadMember(vec3(2.0, 0.0, 0.0), 15) };
}

sys apply_cursor_and_buffs(ts: &mut TacticsState) {
    query(st: &mut UnitStats, buf: Option<&mut Buff>).update(|(st, buf)| {
        if buf.is_some() {
            if let Some(b) = buf {
                st.hp += b.bonus;
                b.bonus = 0;
            }
        }
    });
    ts.total_hp = query(st: &UnitStats).reduce(0, |acc, (st,)| acc + st.hp);
    ts.exit_events += messages<TurnEvent>().reduce(0_u32, |acc, m| acc + (m.code as u32));
    let Some((_, cursor_tf)) = single(e: Entity, tf: &Transform).with<CursorTag>() else {
        return;
    };
    if cursor_tf.translation.x >= 0.0 {
        ts.cursor_reads += 1;
    }
}

sys toggle_dup_cursor(input: &InputSnapshot) {
    if input.just_pressed(Key::D) {
        spawn { EntityName("cursor_dup"), CursorTag, Transform {} };
    }
}

schedule Startup { setup }
schedule Update { toggle_dup_cursor }
schedule FixedUpdate when (in_state(Turn::Player) || in_state(Turn::Reaction)) && !in_state(Overlay::Modal) {
    chain Loop {
        UnitState,
        apply_cursor_and_buffs,
    }
}
"##;
    load_kratu(&mut app, src, "squad_tactics.kratu");
    app.update();

    app.run_fixed(); // Ready -> Moving, leader HP 25+10=35 + member 15 = 50, cursor_reads=1
    assert_eq!(read_res_i32(app.world(), "TacticsState", "total_hp"), 50);
    assert_eq!(read_res_u32(app.world(), "TacticsState", "cursor_reads"), 1);

    app.run_fixed(); // Moving -> Exhausted (on_exit sends TurnEvent(2) x 2 = 4)
    assert_eq!(read_res_u32(app.world(), "TacticsState", "cursor_reads"), 2);
    assert_eq!(read_res_u32(app.world(), "TacticsState", "exit_events"), 4);

    // Duplicate cursor -> single returns None safely -> cursor_reads stays 2
    pulse_key(&mut app, KeyCode::KeyD);
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "TacticsState", "cursor_reads"), 2);
}

#[test]
fn t4_app_05_asset_cascade_game_runtime() {
    let tmp = TempAssetDir::new("v02_app05_cascade");
    tmp.write("shared_prefabs.kratu", "module v02::shared_prefabs;\n");
    let main_v1 = r#"
module v02::asset_cascade_game;
use kalpa::prelude;
use v02::shared_prefabs;

state WaveState { @default Active, Paused }
@immutable component UnitRole { kind: u8 = 1 }
component Health { hp: f32 = 50.0 }
resource GameScore { count: u32 = 0 }

fsm SentinelFsm for entity require(Transform, Health) query(tf: &mut Transform, hp: &Health) {
    @default Guard {
        tick |(tf, _)| { tf.translation.y += 0.5; }
    },
    Downed,
    transition Guard -> Downed when |(_, hp)| hp.hp <= 0.0;
}

prefab Sentinel(pos: vec3) {
    EntityName("sentinel"),
    SentinelFsm::Guard,
    Transform { translation: pos },
    UnitRole { kind: 2 },
    Health { hp: 80.0 },
    ShaderUniforms { params: [0: vec4::ONE, ..] },
}

sys setup { spawn { ..Sentinel(vec3(1.0, 0.0, 0.0)) }; }

sys update_score(score: &mut GameScore) {
    let Some(role) = single(r: &UnitRole) else { return; };
    score.count += role.kind as u32;
}

schedule Startup { setup }
schedule FixedUpdate when in_state(WaveState::Active) && !in_state(WaveState::Paused) {
    SentinelFsm,
    update_score,
}
"#;
    tmp.write("main_game.kratu", main_v1);

    let mut app = TestApp::with_asset_dir(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let main_h = server.load::<KalpaModuleAsset>("main_game.kratu");

    spin_until(&mut app, |w| {
        w.resource::<KratuAssetRegistry>()
            .mod_id_for(main_h.id())
            .is_some()
    });
    let dep_id = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&main_h)
        .expect("main_game")
        .dependencies[0]
        .id();

    app.update();
    app.run_fixed();
    let sentinel = app.expect_entity("sentinel");
    assert_approx_f32(app.translation(sentinel).y, 0.5, "sentinel y");
    assert_eq!(read_res_u32(app.world(), "GameScore", "count"), 2);

    // Cascade reload via dependency modification
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: dep_id });
    app.update();
    assert!(
        !app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    // Broken edit (&mut on @immutable) rolls back cleanly to LKG
    let broken = main_v1.replace("r: &UnitRole", "r: &mut UnitRole");
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&main_h)
        .expect("asset mut")
        .source = broken;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: main_h.id() });
    app.update();
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure()
    );

    app.run_fixed();
    assert_approx_f32(app.translation(sentinel).y, 1.0, "LKG sentinel continues");
    assert_eq!(read_res_u32(app.world(), "GameScore", "count"), 4);
}

#[test]
fn t4_app_06_cube_modernized_runtime_parity() {
    let modern_src = r##"
@meta(title: "Kalpa Live Cube Sandbox v0.2", color: "#38bdf8")
module v02::cube_modernized;
use kalpa::prelude;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Frozen, Pillar;

component CubeMotion require(Transform) {
    euler: vec3 = vec3::ZERO,
    active: bool = true,
}

resource SandboxConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

fn pulse_01(t: f32, freq: f32) -> f32 {
    0.5 + 0.5 * sin(t * freq)
}

prefab PillarTile(x: f32) {
    EntityName("pillar"),
    Pillar,
    Transform { translation: vec3(x, 0.5, -4.0) },
    MeshSource { kind: 0, dims: vec4(0.5, 1.0, 0.5, 0.0) },
    SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
}

prefab HeroCube(pos: vec3) {
    EntityName("hero_cube"),
    Cube,
    CubeMotion {},
    Transform { translation: pos },
    MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
    SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
    SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    children [
        spawn {
            EntityName("orbit_light"),
            Transform { translation: vec3(1.8, 1.5, 1.8) },
            LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
        },
    ],
}

sys setup_scene {
    spawn { ..HeroCube(vec3(0.0, 1.35, 0.0)) };
    let count: u32 = 12;
    spawn_batch(0..count, |i| {
        ..PillarTile((i as f32 - 5.5) * 1.4),
    });
}

@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|(m, _, _)| m.active)
        .probe("active_cubes")
        .update(|(m, tf, surf)| {
            tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            m.euler += vec3(0.65, 1.35, 0.35) * dt;
            tf.rotation = math::quat_from_euler(m.euler);
            surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, pulse_01(t, 1.8));
            debug::gizmo_sphere(tf.translation, 0.08, COLOR_CYAN);
        });
}

sys verify_scene {
    let clamped = query(e: Entity, tf: &mut Transform)
        .with<Cube>()
        .filter(|(_, tf)| tf.translation.y < 0.0)
        .update(|(e, tf)| {
            warn!("Clamping cube {} above floor (y={})", e, tf.translation.y);
            tf.translation.y = 1.35;
        });
    assert!(clamped == 0, "Detected cubes below floor plane!");
}

schedule Startup { setup_scene }
schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
"##;
    let v01_src = r##"
@meta(title: "Kalpa Live Cube Sandbox", color: "#38bdf8")
module sandbox::cube;

extern resource FrameTime;
extern component Transform, SurfaceParams, SurfaceAssets, MeshSource, LightParams, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Frozen, Pillar;

component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}

resource SandboxConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

fn pulse_01(t: f32, freq: f32) -> f32 {
    0.5 + 0.5 * sin(t * freq)
}

sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
        SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(1.8, 1.5, 1.8) },
                LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
            },
        ],
    };
    spawn_batch(0..12, |i| {
        Pillar,
        Transform { translation: vec3((i as f32 - 5.5) * 1.4, 0.5, -4.0) },
        MeshSource { kind: 0, dims: vec4(0.5, 1.0, 0.5, 0.0) },
        SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
    });
}

@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|c| c.m.active)
        .probe("active_cubes")
        .update(|c| {
            c.tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, pulse_01(t, 1.8));
            debug::gizmo_sphere(c.tf.translation, 0.08, COLOR_CYAN);
        });
}

sys verify_scene {
    let clamped = query(e: Entity, tf: &mut Transform)
        .with<Cube>()
        .filter(|c| c.tf.translation.y < 0.0)
        .update(|c| {
            warn!("Clamping cube {} above floor (y={})", c.e, c.tf.translation.y);
            c.tf.translation.y = 1.35;
        });
    assert!(clamped == 0, "Detected cubes below floor plane!");
}

schedule Startup { setup_scene }
schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
"##;

    let mut app_v01 = TestApp::minimal();
    load_kratu(&mut app_v01, v01_src, "cube_v01.kratu");
    app_v01
        .world_mut()
        .insert_resource(Time::<Fixed>::from_hz(60.0));
    app_v01.update();

    let mut app_v02 = TestApp::minimal();
    load_kratu(&mut app_v02, modern_src, "cube_v02.kratu");
    app_v02
        .world_mut()
        .insert_resource(Time::<Fixed>::from_hz(60.0));
    app_v02.update();

    for _ in 0..10 {
        app_v01.run_fixed();
        app_v02.run_fixed();
    }

    let h1 = app_v01.expect_entity("hero_cube");
    let h2 = app_v02.expect_entity("hero_cube");
    let p1 = app_v01.translation(h1);
    let p2 = app_v02.translation(h2);
    assert_approx_f32(p2.x, p1.x, "hero parity x");
    assert_approx_f32(p2.y, p1.y, "hero parity y");
    assert_approx_f32(p2.z, p1.z, "hero parity z");

    let s1 = app_v01
        .world()
        .get::<SurfaceParams>(h1)
        .expect("v01 SurfaceParams");
    let s2 = app_v02
        .world()
        .get::<SurfaceParams>(h2)
        .expect("v02 SurfaceParams");
    assert_approx_f32(s2.base_color[0], s1.base_color[0], "base_color.r parity");
    assert_approx_f32(s2.base_color[1], s1.base_color[1], "base_color.g parity");
    assert_eq!(app_v02.count_named("pillar"), 12);
    assert_eq!(app_v02.world_mut().trigger_once_systems(), 1);
}
