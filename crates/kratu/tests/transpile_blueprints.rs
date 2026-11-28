#![forbid(unsafe_code)]
//! Standalone Bevy `0.20.1` Rust transpiler tests across showcase scripts and edge cases.
//!
//! # Intent
//!
//! Verify that `kratu::transpile_rust` graduates `.kratu` scripts into idiomatic,
//! `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust modules with zero JIT/runtime leftovers
//! (`kalpa_runtime`, `CmdBuf`, string-templated `MaterialExtension`, `.probe(`, `gizmo_`).
//!
//! # How It Delivers
//!
//! Feeds real `.kratu` source (`examples/sandbox/assets/scripts/cube.kratu`, the combat arena
//! script, the hologram field script, and targeted regression scripts) through
//! `parse -> analyze -> transpile_rust` via `transpile_src`, then checks generated attributes,
//! imports (`kalpa_sync` only when rendering sync components are used), query types (`ParamSet`,
//! `par_iter_mut`, hoisted `if let Some(ref [mut] ...)`), and Bevy `0.20.1` API mappings.
//!
//! # Constraints & Order of Operations
//!
//! - Every generated output must start with `#![forbid(unsafe_code)]` and `use bevy::prelude::*;`.
//! - Forbidden JIT/runtime tokens (`kalpa_runtime`, `CmdBuf`, `MaterialExtension`, `.probe(`,
//!   `gizmo_`) are rejected on every run by `transpile_src`.
//! - Pure-ECS modules (such as the combat arena script) must omit `kalpa_sync` and `kalpa_abi`
//!   completely.
//!
//! # Outcomes
//!
//! Ensures transpiled Rust matches Bevy `0.20.1` conventions (`#[component(summary_tick)]`,
//! `#[relationship]`, `#[derive(EntityEvent)]`, `MessageReader`/`MessageWriter`,
//! `NextState::set_if_different`, `try_insert`/`try_remove`/`try_despawn`) without regressions.
//!
//! # Examples
//!
//! ```rust,ignore
//! let rust = transpile_src(combat_arena_src);
//! assert!(!rust.contains("kalpa_sync"));
//! assert!(rust.contains("pub struct DemoArenaPlugin;"));
//! ```

mod common;

use common::{COMBAT_ARENA_SCRIPT, HOLOGRAM_FIELD_SCRIPT, standard_host_schema};
use kratu::mir::{
    kratu_key_bit, kratu_key_bit_to_bevy, kratu_mouse_button_bit, kratu_mouse_button_bit_to_bevy,
};
use kratu::{analyze, parse, transpile_rust};
use std::io::Write as _;
use std::process::{Command, Stdio};

/// Parses, analyzes against `standard_host_schema`, and transpiles `src`, asserting zero
/// parse/sema errors, `#![forbid(unsafe_code)]`, `rustfmt --edition 2024 --check` compliance,
/// and absence of JIT/dev-only or synthetic tokens.
fn transpile_src(src: &str) -> String {
    let parsed = parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, standard_host_schema()).expect("sema failed");
    let rust = transpile_rust(&mir).expect("transpile_rust failed");
    for forbidden in [
        "kalpa_runtime",
        "CmdBuf",
        "MaterialExtension",
        ".probe(",
        "gizmo_",
        "__kratu_",
        "KratuQ",
        "__obs_",
    ] {
        assert!(
            !rust.contains(forbidden),
            "forbidden `{forbidden}` found in:\n{rust}"
        );
    }
    assert!(rust.starts_with("#![forbid(unsafe_code)]"));
    assert!(rust.contains("use bevy::prelude::*;"));
    if let Ok(mut child) = Command::new("rustfmt")
        .args(["--edition", "2024", "--check", "--color=never"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(rust.as_bytes());
        }
        let out = child.wait_with_output().expect("wait rustfmt --check");
        assert!(
            out.status.success(),
            "generated Rust failed `rustfmt --edition 2024 --check`:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    rust
}

/// **What:** Transpiles the live sandbox script (`cube.kratu`) and checks
/// `kalpa_sync`, `InlineStr`, `SandboxCubePlugin`, `summary_tick`, `#[require(Transform)]`,
/// `par_iter_mut()`, `children![`, `spawn_batch(`, `Local<bool>`, `Quat::from_euler`,
/// `Name::new`, `bevy::log::warn!`/`error!`, selective `mut`, author-named bindings, and `DynFixedUpdate`.
///
/// **Why:** Proves the flagship sandbox script graduates cleanly to idiomatic Bevy `0.20.1`
/// Rust without any `kalpa_runtime`, `CmdBuf`, `.probe(`, `gizmo_`, or synthetic `__kratu_` artifacts.
///
/// **How:** Runs `transpile_src` on `include_str!("../../../examples/sandbox/assets/scripts/cube.kratu")`.
#[test]
fn transpiles_cube_sandbox() {
    let src = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
    let rust = transpile_src(src);
    assert!(rust.contains("use kalpa_sync::{KalpaSyncPlugin,"));
    assert!(rust.contains("use kalpa_abi::InlineStr;"));
    assert!(rust.contains("pub struct SandboxCubePlugin;"));
    assert!(rust.contains("#[component(summary_tick)]"));
    assert!(rust.contains("#[require(Transform)]"));
    assert!(rust.contains("par_iter_mut()"));
    assert!(rust.contains("children!["));
    assert!(rust.contains("spawn_batch("));
    assert!(rust.contains("Local<bool>"));
    assert!(rust.contains("Quat::from_euler(EulerRot::XYZ"));
    assert!(rust.contains("Name::new(\"hero_cube\")"));
    assert!(rust.contains("bevy::log::warn!"));
    assert!(rust.contains("bevy::log::error!(\"assertion failed:"));
    assert!(rust.contains("(mut m, mut tf, mut surf)"));
    assert!(rust.contains("cfg: Res<SandboxConfig>"));
    assert!(rust.contains(".lerp("));
    assert!(rust.contains("DynFixedUpdate"));
    assert!(!rust.contains("Dyn_"));
}

/// **What:** Transpiles the combat arena script (`demo::arena`) and verifies zero `kalpa_sync` /
/// `kalpa_abi` imports, `States`/`SubStates`, `SparseSet`, `#[relationship]`,
/// `#[derive(EntityEvent)]`, lifecycle/entity observers, `MessageReader`/`MessageWriter`,
/// `DespawnOnExit`, `set_if_different`, `KeyCode::Enter`, `try_*` commands, clean snake_case
/// observer/FSM names, and stripped redundant wildcard match arms.
///
/// **Why:** Pure-ECS scripts must graduate with zero `kalpa_sync`/`kalpa_abi` dependencies
/// and idiomatic Bevy state/observer/relationship code.
///
/// **How:** Runs `transpile_src` on the combat arena fixture and asserts each Bevy `0.20.1` construct.
#[test]
fn transpiles_combat_arena() {
    let rust = transpile_src(COMBAT_ARENA_SCRIPT);
    assert!(!rust.contains("kalpa_sync"));
    assert!(!rust.contains("kalpa_abi"));
    assert!(rust.contains("pub struct DemoArenaPlugin;"));
    assert!(rust.contains("#[derive(States,"));
    assert!(rust.contains("#[derive(SubStates,"));
    assert!(rust.contains("#[source(MatchState = MatchState::Active)]"));
    assert!(rust.contains("#[component(storage = \"SparseSet\")]"));
    assert!(rust.contains("#[relationship(relationship_target = TargetOfSources)]"));
    assert!(rust.contains("#[derive(EntityEvent,"));
    assert!(rust.contains("On<Damaged>"));
    assert!(rust.contains("On<Add<Raider>>"));
    assert!(rust.contains("On<Remove<Shield>>"));
    assert!(rust.contains("pub fn on_add_raider("));
    assert!(rust.contains("pub fn on_damaged("));
    assert!(rust.contains("pub fn on_remove_shield("));
    assert!(rust.contains("pub fn update_ai_state("));
    assert!(rust.contains("MessageReader<ScoreDelta>"));
    assert!(rust.contains("MessageWriter<ScoreDelta>"));
    assert!(rust.contains("DespawnOnExit(MatchState::Active)"));
    assert!(rust.contains("set_if_different(MatchState::Active)"));
    assert!(rust.contains("KeyCode::Enter"));
    assert!(rust.contains("try_insert("));
    assert!(rust.contains("try_remove::<Shield>()"));
    assert!(rust.contains("try_despawn()"));
    assert!(rust.contains("if let Some(ref mut sh) = sh"));
    assert!(!rust.contains("_ => {}"));
}

/// **What:** Transpiles the hologram field script (`demo::hologram_field`) and checks `kalpa_sync`,
/// `KeyCode::KeyF`, `noise::fbm3(`, `.to_array()` uniform writes, integer `%`/`/` casts,
/// `KratuSet::`, and `DynFixedUpdate`.
///
/// **Why:** Verifies `extern fn` path preservation, `ShaderUniforms` `[f32; 4]` adapter
/// emission, and `OncePre` (`once(pre)`) set ordering.
///
/// **How:** Runs `transpile_src` on the hologram field fixture and checks emitted Rust fragments.
#[test]
fn transpiles_hologram_field() {
    let rust = transpile_src(HOLOGRAM_FIELD_SCRIPT);
    assert!(rust.contains("use kalpa_sync::{KalpaSyncPlugin,"));
    assert!(rust.contains("pub struct DemoHologramFieldPlugin;"));
    assert!(rust.contains("KeyCode::KeyF"));
    assert!(rust.contains("noise::fbm3("));
    assert!(rust.contains(".to_array()"));
    assert!(rust.contains("(i % 8_u32) as f32"));
    assert!(rust.contains("(i / 8_u32) as f32"));
    assert!(rust.contains("KratuSet::"));
    assert!(rust.contains("mut uni"));
    assert!(rust.contains("DynFixedUpdate"));
    assert!(!rust.contains("Dyn_"));
}

/// **What:** Verifies `kratu_key_bit <-> kratu_key_bit_to_bevy` and
/// `kratu_mouse_button_bit <-> kratu_mouse_button_bit_to_bevy` cover valid and out-of-range
/// indices accurately.
///
/// **Why:** `InputSnapshot` bit indices in JIT must map 1:1 to Bevy `KeyCode` / `MouseButton`
/// variants in transpiled Rust.
///
/// **How:** Checks representative keys (`A`, `Z`, `Digit0`, `Up`, `Enter`, `F12`, `CapsLock`),
/// out-of-bounds key `82`, all 5 mouse buttons, and out-of-bounds mouse `5`.
#[test]
fn input_bit_bevy_roundtrip() {
    for (k, expected) in [
        ("A", "KeyCode::KeyA"),
        ("Z", "KeyCode::KeyZ"),
        ("Digit0", "KeyCode::Digit0"),
        ("Up", "KeyCode::ArrowUp"),
        ("Enter", "KeyCode::Enter"),
        ("F12", "KeyCode::F12"),
        ("CapsLock", "KeyCode::CapsLock"),
    ] {
        let bit = kratu_key_bit(k).expect("key bit");
        assert_eq!(kratu_key_bit_to_bevy(bit), Some(expected));
    }
    assert_eq!(kratu_key_bit_to_bevy(82), None);
    for (m, expected) in [
        ("Left", "MouseButton::Left"),
        ("Right", "MouseButton::Right"),
        ("Middle", "MouseButton::Middle"),
        ("Back", "MouseButton::Back"),
        ("Forward", "MouseButton::Forward"),
    ] {
        let bit = kratu_mouse_button_bit(m).expect("mouse bit");
        assert_eq!(kratu_mouse_button_bit_to_bevy(bit), Some(expected));
    }
    assert_eq!(kratu_mouse_button_bit_to_bevy(5), None);
}

/// **What:** Verifies `ParamSet` emission for conflicting queries, `GlobalTransform::forward()`
/// -> `forward().as_vec3()`, `FrameTime` (`Time` + `FrameCount`), `MouseButton::Left`,
/// `AppExit::from_code`, `Option` `unwrap_or` + `if let Some`, `for i in 0..3`, and
/// selective `mut` (`mut h` vs immutable `arm`).
///
/// **Why:** Covers host-type adapters and multi-query `ParamSet` boxing that the showcase
/// scripts do not exercise in combination.
///
/// **How:** Transpiles `test::edge` via `transpile_src` and checks generated signatures/bodies.
#[test]
fn transpiles_param_set_option_global_transform_and_app_exit() {
    let src = r#"
module test::edge;
extern component Transform, GlobalTransform, EntityName;
extern resource FrameTime, InputSnapshot;
extern message AppExit;
struct Bonus { val: f32 = 1.0 }
component Health { hp: f32 = 100.0 }
component Armor { val: f32 = 10.0 }

sys tick_edge(ft: &FrameTime, inp: &InputSnapshot) {
    query(h: &mut Health, gt: &GlobalTransform).update(|c| {
        let fwd = c.gt.forward();
        c.h.hp = c.h.hp + fwd.x + ft.dt + (ft.elapsed as f32) + (ft.frame as f32);
    });
    query(h: &Health, arm: ?&Armor).for_each(|c| {
        if let Some(a) = c.arm {
            let _x = c.h.hp + a.val;
        }
        let opt_b: Option<Bonus> = Some(Bonus { val: 1.0 });
        let _y = opt_b.unwrap_or(Bonus { val: 2.0 }).val;
        let _z = c.arm.is_some();
    });
    if inp.mouse_pressed(MouseButton::Left) {
        let mut sum: i32 = 0;
        for i in 0..3 {
            sum += i;
        }
        let _s = sum;
        send(AppExit { code: 0 });
    }
}
schedule Update {
    tick_edge,
}
"#;
    let rust = transpile_src(src);
    let flat = rust.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(rust.contains("pub struct TestEdgePlugin;"));
    assert!(flat.contains("mut queries: ParamSet<( Query<(&mut Health, &GlobalTransform)>, Query<(&Health, Option<&Armor>)>, )>") || flat.contains("mut queries: ParamSet<(Query<(&mut Health, &GlobalTransform)>, Query<(&Health, Option<&Armor>)>)>"));
    assert!(rust.contains("forward().as_vec3()"));
    assert!(rust.contains("elapsed_secs_f64()"));
    assert!(rust.contains("FrameCount"));
    assert!(rust.contains("MouseButton::Left"));
    assert!(rust.contains("bevy::app::AppExit::from_code("));
    assert!(rust.contains("MessageWriter<bevy::app::AppExit>"));
    assert!(rust.contains("if let Some(arm) = arm"));
    assert!(rust.contains(".unwrap_or("));
    assert!(rust.contains("for i in 0_i32..3_i32"));
    assert!(rust.contains("for (mut h, gt) in &mut q0"));
    assert!(rust.contains("for (h, arm) in &q1"));
}

/// **What:** Verifies struct/option default decoding (`Pair {}`, `OptHolder {}`),
/// `ShaderUniforms.params = [vec4::ZERO; 8]` array conversion (`.map(|v| v.to_array())`),
/// `kalpa_sync` import & `#[require(SurfaceParams)]` / `try_remove::<SurfaceParams>()`, and
/// read-only vs. write `if let Some(ref ...)` / `if let Some(ref mut ...)` hoisting.
///
/// **Why:** Ensures non-mutated `?&mut OptVal` columns stay immutable (`ref`, no `mut`) and
/// `c.opt.is_some()` folds to `true` inside hoisted `Some` blocks without borrow conflicts.
///
/// **How:** Transpiles `test::regressions` via `transpile_src` and verifies emitted bindings.
#[test]
fn transpiles_struct_defaults_option_defaults_sync_arrays_and_imports() {
    let src = r#"
module test::regressions;
extern component SurfaceParams, ShaderUniforms;

enum Mode { Idle, Run }
struct Pair { a: f32 = 1.0, b: vec4 = vec4(1.0, 2.0, 3.0, 4.0) }
struct OptHolder {
    flag: Option<bool> = Some(true),
    st: Option<Mode> = Some(Mode::Run),
    num: Option<f32> = Some(3.5),
}
component Tag require(SurfaceParams) { v: f32 = 2.0 }
component OptVal { v: f32 = 5.0 }
component OptMut { v: f32 = 5.0 }

sys check_all() {
    let p0 = Pair {};
    let p1 = Pair { a: 2.0 };
    let oh = OptHolder {};
    let _sum = p0.a + p1.b.w + oh.num.unwrap_or(0.0);
    query(uni: &mut ShaderUniforms).update(|c| {
        c.uni.params = [vec4::ZERO; 8];
    });
    query(e: Entity, opt: ?&mut OptVal).for_each(|c| {
        if let Some(_o) = c.opt {
            let _ok = c.opt.is_some();
        }
        remove<SurfaceParams>(c.e);
    });
    query(opt: ?&mut OptMut).update(|c| {
        if let Some(o) = c.opt {
            let _ok = c.opt.is_some();
            c.opt.v = o.v + 1.0;
        }
    });
}
schedule Update { check_all, }
"#;
    let rust = transpile_src(src);
    assert!(rust.contains("use kalpa_sync::{KalpaSyncPlugin, ShaderUniforms, SurfaceParams};"));
    assert!(rust.contains("#[require(SurfaceParams)]"));
    assert!(rust.contains("try_remove::<SurfaceParams>()"));
    assert!(rust.contains("a: 1.0"));
    assert!(rust.contains("b: Vec4::new(1.0, 2.0, 3.0, 4.0)"));
    assert!(rust.contains("flag: Some(true)"));
    assert!(rust.contains("st: Some(Mode::Run)"));
    assert!(rust.contains("num: Some(3.5)"));
    assert!(rust.contains(".map(|v| v.to_array());"));
    assert!(rust.contains("if let Some(ref opt) = opt"));
    assert!(rust.contains("if let Some(ref mut opt) = opt"));
    assert!(rust.contains("query_3.par_iter_mut().for_each(|mut opt|"));
    assert!(rust.contains("for (e, opt) in &mut query_2"));
    assert!(rust.contains("let _ok: bool = true;"));
}

/// **What:** Verifies binary-cast parenthesization (`(x + 2) as f32`), non-`ref` `Some`
/// hoisting inside `.any(...)` iterator closures, inline 2-query `ParamSet`,
/// and commutative `.reduce(0, |acc, c| c.v.x + acc)` -> `acc += ...`.
///
/// **Why:** Prevents operator-precedence bugs on `as`, borrow errors on `Option<&mut T>`
/// inside `Iterator::any`, and inline `ParamSet` regressions.
///
/// **How:** Transpiles `test::iter4` via `transpile_src` and asserts exact Rust syntax.
#[test]
fn transpiles_cast_precedence_readonly_opt_any_small_paramset_and_commutative_reduce() {
    let src = r#"
module test::iter4;
component Val { x: i32 = 1, y: u32 = 2 }
component OptW { flag: bool = false }
component Flag { a: bool = true }

sys check_iter4() {
    query(v: &Val).for_each(|c| {
        let _cast = (c.v.x + 2) as f32;
        let _rem = (c.v.y % 4_u32) as f32;
    });
    let _any = query(w: ?&mut OptW, f: &Flag).any(|c| {
        if let Some(wv) = c.w { wv.flag || c.f.a } else { false }
    });
    query(w: ?&mut OptW, f: &Flag).update(|c| {
        if let Some(wv) = c.w { if c.f.a { c.w.flag = !wv.flag; } }
    });
    let _sum = query(v: &Val).reduce(0, |acc, c| c.v.x + acc);
}
schedule Update { check_iter4, }
"#;
    let rust = transpile_src(src);
    let flat = rust.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(rust.contains("(v.x + 2_i32) as f32"));
    assert!(rust.contains("(v.y % 4_u32) as f32"));
    assert!(rust.contains("if let Some(w) = w"));
    assert!(!rust.contains("if let Some(ref w)"));
    assert!(
        flat.contains(
            "ParamSet<( Query<(Option<&mut OptW>, &Flag)>, Query<(Option<&mut OptW>, &Flag)>, )>"
        ) || flat.contains(
            "ParamSet<(Query<(Option<&mut OptW>, &Flag)>, Query<(Option<&mut OptW>, &Flag)>)>"
        )
    );
    assert!(rust.contains("acc += v.x;"));
}
