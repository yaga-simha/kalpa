//! End-to-end `kalpa_runtime` tests for Milestone M1 (Google Doc Remedy 6):
//! - `use kalpa::prelude;` asset dependency scanning (`KalpaModuleLoader` skips `kalpa/prelude.kratu`)
//!   and live Bevy `World` execution.
//! - Live JIT execution of `Option<&T>` / `Option<&mut T>` `.is_some()` / `.is_none()` / `.unwrap_or()`
//!   (including zero-byte payloads like `0.0` that previously failed byte-0 probing!).
//! - Live JIT execution of sparse fixed-array initialization and bidirectional integer inference.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use bevy::asset::AssetServer;
use bevy::prelude::{Assets, Transform};
use common::{TempAssetDir, TestApp, assert_approx_f32};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, KalpaModuleAsset, KalpaWorldExt, KratuAssetRegistry, ShaderUniforms,
};

#[test]
fn prelude_asset_loading_omits_virtual_import_and_executes_m1_features_in_jit() {
    let tmp = TempAssetDir::new("m1_prelude");
    tmp.write("helper_mod.kratu", "module m1::helper_mod;\n");
    tmp.write(
        "main.kratu",
        r#"
module m1::runtime_main;
use kalpa::prelude;
use m1::helper_mod;

enum Mode { Off = 0, Ready = 1 }
struct Bonus { v: f32 = 99.0 }
component TagZero { x: f32 = 0.0 }
component OptFlag { active: bool = false }
component OptMode { mode: Mode = Mode::Ready }
component OptMut { v: f32 = 1.0 }
component OptFields {
    opt_zero: Option<f32> = None,
    opt_bonus: Option<Bonus> = None,
}
@sparse component SparseBox {
    buf: [u8; 65536] = [0: 1_u8, 65000: 2_u8, ..],
    quats: [quat; 3] = [..],
}
resource Results {
    some_zero_ok: bool = false,
    none_ok: bool = false,
    unwrap_ok: bool = false,
    flag_none_ok: bool = false,
    mode_some_ok: bool = false,
    sparse_ok: bool = false,
    int_sum: u32 = 0,
}

sys setup {
    // Entity 1: has TagZero (first byte = 0x00!), OptMode(Ready), OptMut(1.0), SparseBox; NO OptFlag
    spawn {
        EntityName("ent_some"),
        Transform { translation: vec3(0.0, 2.0, 0.0) },
        ShaderUniforms { params: [0: vec4(7.0, 8.0, 9.0, 10.0), ..] },
        TagZero { x: 0.0 },
        OptMode { mode: Mode::Ready },
        OptMut { v: 1.0 },
        OptFields { opt_zero: Some(0.0), opt_bonus: None },
        SparseBox {},
    };
    // Entity 2: NO TagZero, NO OptMut, NO OptMode; HAS OptFlag(false)
    spawn {
        EntityName("ent_none"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
        OptFlag { active: false },
    };
}

sys verify_m1(res: &mut Results, time: &FrameTime) {
    let _dt = time.dt;
    let count: u32 = 4;
    let mut acc = 0;
    for i in 0..count {
        acc += i;
    }
    for j in 0..=1_u32 {
        acc += j;
    }
    res.int_sum = acc;

    query(
        _e: Entity,
        tf: &mut Transform,
        tz: Option<&TagZero>,
        fl: Option<&OptFlag>,
        md: Option<&OptMode>,
        om: Option<&mut OptMut>,
        of: Option<&OptFields>,
        sb: Option<&SparseBox>,
    ).update(|c| {
        if c.tz.is_some() {
            // Must be true even though TagZero.x == 0.0 (all-zero bytes)!
            res.some_zero_ok = true;
            c.tf.rotation = math::quat_from_euler(vec3(0.0, 0.5, 0.0));
        }
        if c.tz.is_none() {
            res.none_ok = true;
        }
        if c.fl.is_none() {
            res.flag_none_ok = true;
        }
        if c.md.is_some() {
            if let Some(m) = c.md {
                if m.mode == Mode::Ready {
                    res.mode_some_ok = true;
                }
            }
        }
        if let Some(fields) = c.of {
            let b = fields.opt_bonus.unwrap_or(Bonus {});
            if fields.opt_zero.is_some() && fields.opt_bonus.is_none() && b.v > 90.0 {
                res.unwrap_ok = true;
            }
        }
        if c.om.is_some() {
            c.om.v = 12.5;
        }
        if c.sb.is_some() {
            if let Some(s) = c.sb {
                let rt_arr: [u8; 65536] = [0: 3_u8, 65000: 4_u8, ..];
                if s.buf[0] == 1_u8
                    && s.buf[1] == 0_u8
                    && s.buf[65000] == 2_u8
                    && s.quats[2].w > 0.99
                    && rt_arr[0] == 3_u8
                    && rt_arr[1234] == 0_u8
                    && rt_arr[65000] == 4_u8
                {
                    res.sparse_ok = true;
                }
            }
        }
    });
}

schedule Startup { setup }
schedule FixedUpdate { verify_m1 }
"#,
    );

    let mut app = TestApp::with_asset_dir(tmp.path());
    let main_handle = app
        .world()
        .resource::<AssetServer>()
        .load::<KalpaModuleAsset>("main.kratu");

    let mut loaded = false;
    for _ in 0..300 {
        app.update();
        let reg_ready = !app.world().resource::<KratuAssetRegistry>().is_empty();
        let asset_ready = app
            .world()
            .resource::<Assets<KalpaModuleAsset>>()
            .get(&main_handle)
            .is_some();
        if reg_ready && asset_ready {
            loaded = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(loaded, "timed out waiting for main.kratu asset + registry");

    // `KalpaModuleAsset.imports` must omit virtual `kalpa::prelude` while retaining `m1::helper_mod`.
    let asset = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&main_handle)
        .expect("main.kratu asset");
    assert_eq!(asset.imports, vec!["m1::helper_mod".to_owned()]);
    assert_eq!(asset.dependencies.len(), 1);

    // Run Startup + FixedUpdate.
    app.update();
    app.run_fixed();

    let ent_some = app.expect_entity("ent_some");
    let ent_none = app.expect_entity("ent_none");
    assert_approx_f32(app.translation(ent_some).y, 2.0, "ent_some y");
    assert_approx_f32(app.translation(ent_none).y, 0.0, "ent_none y");

    // Verify `ShaderUniforms` sparse init `[0: vec4(7,8,9,10), ..]` on ent_some.
    let uni = app
        .world()
        .entity(ent_some)
        .get::<ShaderUniforms>()
        .expect("ShaderUniforms");
    assert_approx_f32(uni.params[0][0], 7.0, "sparse ShaderUniforms.params[0][0]");
    assert_approx_f32(uni.params[1][0], 0.0, "sparse ShaderUniforms.params[1][0]");

    // Verify `Transform` rotation set via `math::quat_from_euler` imported from `kalpa::prelude`.
    let rot = app
        .world()
        .entity(ent_some)
        .get::<Transform>()
        .expect("Transform")
        .rotation;
    assert!(
        rot.y.abs() > 0.1,
        "expected non-zero y rotation, got {rot:?}"
    );

    // Read back `Results` fields via dynamic resource inspection in a second query/check or helper reload.
    // Let's also verify `Results` values directly by running a small verification script via `reload_kratu_source`
    // or reading raw bytes — wait: `Results` is a dynamic Kratu resource, so we can inspect it via a helper
    // or assert an `assert!` inside a `once` check! Let's run a follow-up `once` assertion script? Even better,
    // verify inside `verify_m1` using `Transform.translation.x` on `ent_some` (which is a real Bevy component)!
    // Wait: let's test `Results` directly in a dedicated test below using `Transform.translation` markers!
    let _ = DEFAULT_MOD_HEAP_LIMIT;
}

#[test]
fn jit_executes_m1_option_is_some_is_none_unwrap_or_sparse_and_int_infer() {
    let mut app = TestApp::minimal();
    let src = r#"
module m1::jit_exec_check;
use kalpa::prelude;

enum Mode { Off = 0, Ready = 1 }
struct Bonus { v: f32 = 99.0 }
component TagZero { x: f32 = 0.0 }
component OptFlag { active: bool = false }
component OptMode { mode: Mode = Mode::Ready }
component OptMut { v: f32 = 1.0 }
component OptFields {
    opt_zero: Option<f32> = None,
    opt_bonus: Option<Bonus> = None,
}
@sparse component SparseBox {
    buf: [u8; 65536] = [0: 1_u8, 65000: 2_u8, ..],
    quats: [quat; 3] = [..],
}
component Out {
    some_zero: f32 = 0.0,
    is_none_hit: f32 = 0.0,
    unwrap_hit: f32 = 0.0,
    narrowed_mut: f32 = 0.0,
    sparse_hit: f32 = 0.0,
    int_sum: u32 = 0,
    reduce_sum: u32 = 0,
}
component Pts { v: u32 = 3 }

sys setup {
    spawn {
        EntityName("marker"),
        Transform {},
        Out {},
    };
    spawn {
        EntityName("ent_some"),
        Transform {},
        TagZero { x: 0.0 },
        OptMode { mode: Mode::Ready },
        OptMut { v: 1.0 },
        OptFields { opt_zero: Some(0.0), opt_bonus: None },
        SparseBox {},
        Pts { v: 7 },
    };
    spawn {
        EntityName("ent_none"),
        Transform {},
        OptFlag { active: false },
        Pts { v: 11 },
    };
}

sys run_checks {
    let count: u32 = 4;
    let mut acc = 0;
    for i in 0..count {
        acc += i;
    }
    for j in 0..=2_u32 {
        acc += j;
    }
    let reduced = query(p: &Pts).reduce(0, |s, p| s + p.p.v);

    let mut some_zero_ok = 0.0;
    let mut none_ok = 0.0;
    let mut unwrap_ok = 0.0;
    let mut narrowed_v = 0.0;
    let mut sparse_ok = 0.0;
    let mut copy_ok = 0.0;
    let mut gtf_ok = 0.0;

    query(
        tz: Option<&TagZero>,
        fl: Option<&OptFlag>,
        md: Option<&OptMode>,
        om: Option<&mut OptMut>,
        of: Option<&OptFields>,
        sb: Option<&SparseBox>,
        gtf: Option<&GlobalTransform>,
    ).with<Transform>().for_each(|c| {
        if c.tz.is_some() {
            let _tzx = c.tz.x;
            let _copy_tz = c.tz;
            if _copy_tz.is_some() && !_copy_tz.is_none() {
                copy_ok += 1.0;
            }
            some_zero_ok += 1.0 + _tzx;
        }
        if c.tz.is_none() && c.fl.is_some() {
            none_ok += 1.0;
        }
        if let Some(fields) = c.of {
            let b = fields.opt_bonus.unwrap_or(Bonus {});
            if fields.opt_zero.is_some() && fields.opt_bonus.is_none() && b.v > 90.0 {
                unwrap_ok += 1.0;
            }
        }
        if (c.om.is_some()) {
            c.om.v = c.om.v + 11.5;
            narrowed_v = c.om.v;
            if let Some(cur) = c.om {
                let _ = cur.v;
            }
            let _ok = c.om.is_some();
        }
        if c.gtf.is_some() && c.gtf.up().y > 0.5 {
            let _f = c.gtf.forward();
            gtf_ok += 1.0;
        }
        if c.md.is_some() && c.sb.is_some() {
            let rt_arr: [u8; 65536] = [0: 3_u8, 65000: 4_u8, ..];
            if c.sb.buf[0] == 1_u8
                && c.sb.buf[1] == 0_u8
                && c.sb.buf[65000] == 2_u8
                && c.sb.quats[2].w > 0.99
                && rt_arr[0] == 3_u8
                && rt_arr[1234] == 0_u8
                && rt_arr[65000] == 4_u8
            {
                sparse_ok += 1.0;
            }
        }
    });

    query(tf: &mut Transform, _o: &Out).update(|c| {
        c.tf.translation.x = some_zero_ok * 10.0 + none_ok + copy_ok * 100.0;
        c.tf.translation.y = unwrap_ok * 10.0 + sparse_ok + gtf_ok * 100.0;
        c.tf.translation.z = narrowed_v + (acc as f32) + (reduced as f32);
    });
}

schedule Startup { setup }
schedule FixedUpdate { run_checks }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m1_jit.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload_kratu_source");

    app.update();
    app.run_fixed();

    let marker = app.expect_entity("marker");
    let tr = app.translation(marker);
    // some_zero_ok == 1.0, none_ok == 1.0, copy_ok == 1.0 -> 111.0
    assert_approx_f32(tr.x, 111.0, "Option is_some(0.0)/is_none + copy_opt");
    // unwrap_ok == 1.0, sparse_ok == 1.0, gtf_ok == 3.0 (marker + ent_some + ent_none) -> 311.0
    assert_approx_f32(
        tr.y,
        311.0,
        "Option unwrap_or + 64K sparse array + narrowed GlobalTransform",
    );
    // narrowed_v == 12.5, acc == (0+1+2+3)+(0+1+2) == 9, reduced == 7+11 == 18 -> 39.5
    assert_approx_f32(tr.z, 39.5, "narrowed OptMut + ForRange u32 + reduce u32");
}

#[test]
fn jit_executes_m1_iter4_match_opt_eq_and_paren_if_let() {
    let mut app = TestApp::minimal();
    let src = r#"
module m1::jit_iter4_match_eq;
use kalpa::prelude;

component TagZero { x: f32 = 0.0 }
fsm Mode for entity { @default Idle, Active }
component Out {}

sys setup {
    spawn {
        EntityName("marker"),
        Transform {},
        Out {},
    };
    spawn {
        EntityName("ent_some"),
        Transform {},
        TagZero { x: 0.0 },
    };
    spawn {
        EntityName("ent_none"),
        Transform {},
        Mode::Active,
    };
}

sys run_checks {
    let mut match_some = 0.0;
    let mut match_none = 0.0;
    let mut match_val = 0.0;
    let mut m_expr_sum = 0.0;
    let mut paren_iflet = 0.0;
    let mut eq_none = 0.0;
    let mut ne_none = 0.0;
    let mut eq_copy = 0.0;
    let mut eq_some_zero = 0.0;
    let mut enum_some = 0.0;
    let mut enum_none = 0.0;
    let mut enum_eq_none = 0.0;
    let mut and_if_match_ok = 0.0;

    let flag = true;
    query(tz: Option<&TagZero>, mc: Option<&Mode>).with<Transform>().without<Out>().for_each(|c| {
        match c.tz {
            Some(v) => {
                match_some += 1.0;
                match_val += v.x + 10.0;
            }
            None => {
                match_none += 1.0;
            }
        }
        m_expr_sum += match c.tz {
            Some(v) => v.x + 2.0,
            None => 5.0,
        };
        if let Some(v) = (c.tz) {
            paren_iflet += v.x + 1.0;
        }
        let copy_tz = c.tz;
        if c.tz == None { eq_none += 1.0; }
        if c.tz != None { ne_none += 1.0; }
        if c.tz == copy_tz { eq_copy += 1.0; }
        if let Some(v) = c.tz {
            if c.tz == Some(v) { eq_some_zero += 1.0; }
        }

        match c.mc {
            Some(m) => {
                match m {
                    Mode::Idle => {}
                    Mode::Active => { enum_some += 1.0; }
                }
            }
            None => {
                enum_none += 1.0;
            }
        }
        if c.mc == None { enum_eq_none += 1.0; }

        if c.tz.is_some()
            && if flag {
                let tmp = c.tz.x;
                tmp >= 0.0
            } else {
                false
            }
            && match flag {
                true => c.tz.x >= 0.0,
                false => false,
            }
        {
            and_if_match_ok += 1.0;
        }
    });

    query(tf: &mut Transform, _o: &Out).update(|c| {
        c.tf.translation.x = match_some * 100.0 + match_none * 10.0 + match_val + paren_iflet;
        c.tf.translation.y = m_expr_sum * 100.0 + eq_none * 10.0 + ne_none + eq_copy * 0.1;
        c.tf.translation.z = eq_some_zero * 100.0 + enum_some * 10.0 + enum_none + enum_eq_none * 0.1 + and_if_match_ok * 0.01;
    });
}

schedule Startup { setup }
schedule FixedUpdate { run_checks }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m1_jit_iter4.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload_kratu_source");

    app.update();
    app.run_fixed();

    let marker = app.expect_entity("marker");
    let tr = app.translation(marker);
    // match_some=1, match_none=1, match_val=10, paren_iflet=1 -> 121.0
    assert_approx_f32(tr.x, 121.0, "match_some/none/val + paren if let");
    // m_expr_sum=7, eq_none=1, ne_none=1, eq_copy=2 -> 711.2
    assert_approx_f32(tr.y, 711.2, "match expr + == None / != None / == copy");
    // eq_some_zero=1, enum_some=1, enum_none=1, enum_eq_none=1, and_if_match_ok=1 -> 111.11
    assert_approx_f32(tr.z, 111.11, "== Some(zero) + match/eq enum + && if/match");
}
