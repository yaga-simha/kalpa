//! `rustc --crate-type lib --edition 2024 -D warnings` compilation gate for transpiled `.kratu` scripts.
//!
//! # Intent
//! Prove that `kratu::transpile_rust` emits valid, warning-free Bevy `0.20.1` Rust across
//! `hologram_field`, all standalone arcade scripts, `test::{edge, regressions, iter4}`, and
//! Rust-2024 keyword-collision / transpiler edge-case fixtures.
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use kratu::mir::MirType;
use kratu::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, standard_host_schema};

struct DepsPaths {
    deps_dir: PathBuf,
    bevy_rlib: PathBuf,
    kalpa_sync_rlib: PathBuf,
    kalpa_abi_rlib: PathBuf,
}

static DEPS: OnceLock<DepsPaths> = OnceLock::new();

fn all_rlibs(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut matches: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".rlib"))
        })
        .collect();
    matches.sort_by_key(|p| {
        std::cmp::Reverse(
            fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH),
        )
    });
    matches
}

fn deps_paths() -> &'static DepsPaths {
    DEPS.get_or_init(|| {
        let exe = std::env::current_exe().expect("current_exe");
        let deps_dir = exe.parent().expect("test binary parent deps dir").to_path_buf();
        let bevy_candidates = all_rlibs(&deps_dir, "libbevy-");
        let sync_candidates = all_rlibs(&deps_dir, "libkalpa_sync-");
        let abi_candidates = all_rlibs(&deps_dir, "libkalpa_abi-");
        assert!(!bevy_candidates.is_empty(), "missing libbevy-*.rlib");
        assert!(!sync_candidates.is_empty(), "missing libkalpa_sync-*.rlib");
        assert!(!abi_candidates.is_empty(), "missing libkalpa_abi-*.rlib");

        let probe_dir = std::env::temp_dir().join(format!("kalpa_abi_probe_{}", std::process::id()));
        fs::create_dir_all(&probe_dir).expect("mkdir probe");
        let probe_rs = probe_dir.join("probe.rs");
        let probe_out = probe_dir.join("libprobe.rlib");
        fs::write(
            &probe_rs,
            "use bevy::prelude::*;\nuse kalpa_sync::{KalpaSyncPlugin, ShaderUniforms, SurfaceAssets};\nuse kalpa_abi::InlineStr;\npub fn p(mut q: Query<&mut ShaderUniforms>) -> (Vec3, SurfaceAssets) { let _ = &mut q; (Vec3::ZERO, SurfaceAssets { frag_shader: InlineStr::<128>::new(), ..Default::default() }) }\npub fn build_probe(app: &mut App) { app.add_plugins(KalpaSyncPlugin); }\n",
        )
        .expect("write probe");

        let mut matched: Option<(PathBuf, PathBuf, PathBuf)> = None;
        'outer: for sync_rlib in &sync_candidates {
            for bevy_rlib in &bevy_candidates {
                for abi_rlib in &abi_candidates {
                    let ok = Command::new("rustc")
                        .args(["--crate-type", "lib", "--edition", "2024", "-L"])
                        .arg(format!("dependency={}", deps_dir.display()))
                        .arg("--extern")
                        .arg(format!("bevy={}", bevy_rlib.display()))
                        .arg("--extern")
                        .arg(format!("kalpa_sync={}", sync_rlib.display()))
                        .arg("--extern")
                        .arg(format!("kalpa_abi={}", abi_rlib.display()))
                        .arg(&probe_rs)
                        .arg("-o")
                        .arg(&probe_out)
                        .output()
                        .is_ok_and(|o| o.status.success());
                    if ok {
                        matched = Some((bevy_rlib.clone(), sync_rlib.clone(), abi_rlib.clone()));
                        break 'outer;
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&probe_dir);

        let (bevy_rlib, kalpa_sync_rlib, kalpa_abi_rlib) = matched.unwrap_or_else(|| {
            (
                bevy_candidates[0].clone(),
                sync_candidates[0].clone(),
                abi_candidates[0].clone(),
            )
        });

        DepsPaths {
            deps_dir,
            bevy_rlib,
            kalpa_sync_rlib,
            kalpa_abi_rlib,
        }
    })
}

fn arcade_host_schema() -> HostSchema {
    let mut schema = standard_host_schema();
    schema.components.push(HostTypeSchema {
        name: "CameraParams".into(),
        schema_hash: 99,
        size: 32,
        align: 4,
        readonly: false,
        fields: vec![
            HostFieldSchema {
                name: "clear_color".into(),
                ty: MirType::Vec4,
                offset: 0,
                size: 16,
                align: 4,
                readonly: false,
            },
            HostFieldSchema {
                name: "fov_deg".into(),
                ty: MirType::F32,
                offset: 16,
                size: 4,
                align: 4,
                readonly: false,
            },
            HostFieldSchema {
                name: "near".into(),
                ty: MirType::F32,
                offset: 20,
                size: 4,
                align: 4,
                readonly: false,
            },
            HostFieldSchema {
                name: "far".into(),
                ty: MirType::F32,
                offset: 24,
                size: 4,
                align: 4,
                readonly: false,
            },
            HostFieldSchema {
                name: "active".into(),
                ty: MirType::U8,
                offset: 28,
                size: 1,
                align: 1,
                readonly: false,
            },
        ],
        default_bytes: vec![0; 32],
    });
    schema.extern_fns.push(HostFnSig {
        path: "noise::fbm3".into(),
        symbol: "noise_fbm3".into(),
        params: vec![MirType::Vec3, MirType::U32],
        ret: MirType::F32,
    });
    schema.extern_systems.push("host::sync_bounds".into());
    schema
}

fn compile_rust_deny_warnings(label: &str, rust_src: &str) {
    let deps = deps_paths();
    let safe_label: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let tmp_dir = std::env::temp_dir().join(format!("kalpa_rustc_gate_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let rs_path = tmp_dir.join(format!("{safe_label}.rs"));
    let rlib_path = tmp_dir.join(format!("lib{safe_label}.rlib"));
    fs::write(&rs_path, rust_src).expect("write temp rs");

    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2024",
            "-D",
            "warnings",
            "-L",
        ])
        .arg(format!("dependency={}", deps.deps_dir.display()))
        .arg("--extern")
        .arg(format!("bevy={}", deps.bevy_rlib.display()))
        .arg("--extern")
        .arg(format!("kalpa_sync={}", deps.kalpa_sync_rlib.display()))
        .arg("--extern")
        .arg(format!("kalpa_abi={}", deps.kalpa_abi_rlib.display()))
        .arg(&rs_path)
        .arg("-o")
        .arg(&rlib_path)
        .output()
        .expect("invoke rustc");

    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&rlib_path);

    assert!(
        out.status.success(),
        "rustc --crate-type lib --edition 2024 -D warnings failed for `{label}`:\n{}\n--- source ---\n{}",
        String::from_utf8_lossy(&out.stderr),
        rust_src
    );
}

fn transpile_and_compile_rustc(label: &str, kratu_src: &str, preamble: &str) {
    let schema = arcade_host_schema();
    let parsed = kratu::parse(kratu_src);
    assert!(
        parsed.diagnostics.is_empty(),
        "{label} parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = kratu::analyze(&parsed, &schema)
        .unwrap_or_else(|e| panic!("{label} analyze failed: {e:#?}"));
    let rust = kratu::transpile_rust(&mir)
        .unwrap_or_else(|e| panic!("{label} transpile_rust failed: {e}"));
    let full = if preamble.is_empty() {
        rust
    } else {
        let mut inner_attrs = String::new();
        let mut rest_idx = 0usize;
        for line in rust.split_inclusive('\n') {
            if line.trim_start().starts_with("#![") || line.trim().is_empty() {
                inner_attrs.push_str(line);
                rest_idx += line.len();
            } else {
                break;
            }
        }
        format!("{inner_attrs}{preamble}\n{}", &rust[rest_idx..])
    };
    compile_rust_deny_warnings(label, &full);
}

#[test]
fn rustc_compiles_hologram_field_and_standalone_arcade_scripts_with_deny_warnings() {
    let hologram_src = include_str!("fixtures/hologram_field.kratu");
    let noise_mod = "pub mod noise { pub fn fbm3(p: bevy::math::Vec3, octaves: u32) -> f32 { (p.x + p.z) * 0.25 + octaves as f32 * 0.05 } }";
    transpile_and_compile_rustc("hologram_field", hologram_src, noise_mod);

    let arcade_scripts: [(&str, &str); 8] = [
        (
            "neon_breaker",
            include_str!("../assets/scripts/games/neon_breaker.kratu"),
        ),
        (
            "cyber_snake",
            include_str!("../assets/scripts/games/cyber_snake.kratu"),
        ),
        (
            "astro_vector",
            include_str!("../assets/scripts/games/astro_vector.kratu"),
        ),
        (
            "dungeon_tactics",
            include_str!("../assets/scripts/games/dungeon_tactics.kratu"),
        ),
        (
            "sky_hopper",
            include_str!("../assets/scripts/games/sky_hopper.kratu"),
        ),
        (
            "orbital_td",
            include_str!("../assets/scripts/games/orbital_td.kratu"),
        ),
        (
            "marble_labyrinth",
            include_str!("../assets/scripts/games/marble_labyrinth.kratu"),
        ),
        (
            "coliseum_fx",
            include_str!("../assets/scripts/games/coliseum_fx.kratu"),
        ),
    ];

    for (name, src) in arcade_scripts {
        transpile_and_compile_rustc(name, src, "");
    }
}

#[test]
fn rustc_compiles_transpiled_blueprints_edge_regressions_iter4_with_deny_warnings() {
    let test_edge = r#"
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
schedule Update { tick_edge }
"#;

    let test_regressions = r#"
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
schedule Update { check_all }
"#;

    let test_iter4 = r#"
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
schedule Update { check_iter4 }
"#;

    transpile_and_compile_rustc("test_edge", test_edge, "");
    transpile_and_compile_rustc("test_regressions", test_regressions, "");
    transpile_and_compile_rustc("test_iter4", test_iter4, "");
}

#[test]
fn rustc_compiles_transpiler_p0_p2_keyword_and_edge_regressions_with_deny_warnings() {
    // Covers Phase 2 transpiler P0/P1/P2 fixes from #9 (`transpile-fixer`):
    // - Block / temp-wrapped `IfExpr` without `else`
    // - Rust 2024 keyword collisions (`type`, `match`, `ref`, `move`, `loop`, `async`, `gen`, `dyn`, `do`, `pub`, `unsafe`, `Self`, `query`, `commands`, `time`)
    // - `SubStates` `in_state(...)`
    // - `QueryExpr` unparenthesized in binary ops
    // - `InlineStr::from_str_trunc::<N>` on `.len()` / `==` / `info!` and `Enum` in `info!`
    // - `spawn_batch` capturing `Res` used afterwards
    // - Helper `fn` parameter shadowing (`tmp`)
    // - `PartialEq` on components, `AppExit` struct literal, `(1 as bool)`, `abs(1_u32)`, `mix(v1, v2, vec3_t)`
    // - Unused variables / `unused_mut` / `debug::gizmo_*`-only locals under `-D warnings`
    let src = r#"
module test::transpiler_edge_matrix;

extern resource FrameTime;
extern component Transform, EntityName;
extern message AppExit;

state Mode { @default Off, On }
substate Phase of Mode::On { @default Active, Done }
enum Kind { A, B }
relation Link;

struct Self {
    gen: f32 = 1.0,
    do: i32 = 2,
    pub: u32 = 3,
    unsafe: bool = false,
}

component GenComp { v: f32 = 1.0 }
component User require(GenComp) { val: f32 = 2.0 }
component CfgHost { val: f32 = 5.0 }
resource Cfg { val: f32 = 3.0 }
resource QRes { val: f32 = 5.0 }
component OptC { v: f32 = 1.0 }
entity event Coll { entity: u32 = 1, event_target: u32 = 2 }
message Ping { pts: i32 = 1 }

fn calc(tmp: f32) -> vec3 {
    let v = vec3(sin(tmp));
    v + vec3(tmp, 0.0, 0.0)
}

fn unused_param_fn(unused_p: i32) -> i32 {
    let mut unmut = 1;
    unmut
}

sys keyword_and_expr_sys(
    cfg: &Cfg,
    time: &FrameTime,
    query: &QRes,
) {
    let _kw_match = 1;
    let _kw_ref = 2;
    let _kw_move = 3;
    let _kw_loop = 4;
    let _kw_async = 5;
    let _kw_dyn = 6;
    let _kw_query = query.val;
    let _kw_commands = time.dt;
    let _kw_time = unused_param_fn(1);

    let s = Self {};
    let _v = calc(s.gen) + vec3(s.do as f32, s.pub as f32, if s.unsafe { 1.0 } else { 0.0 });
    let _blk = { let a = 1; a + 2 };

    spawn_batch(0_u32..2_u32, |i| {
        Transform { translation: vec3(sin(i as f32)) },
        CfgHost { val: cfg.val },
    });
    let _cfg_after = cfg.val;

    let q_plus = query(u: &User).count() + 1;
    let q_flt_cnt = query(u: &User).filter(|c| c.u.val > 0.0).count();
    let _qp = q_plus + q_flt_cnt;

    let _len = "hello".len();
    let _eq_s = "a" == "b";
    info!("str={} enum={}", "hi", Kind::A);

    let _if_sin = sin(if true { 1.0 } else { 2.0 });
    let _b = 1 != 0;
    let _au = abs(-1_i32);
    let _mv = mix(vec3::ZERO, vec3::ONE, vec3(0.5));

    let gz_only = vec3(1.0, 2.0, 3.0);
    debug::gizmo_sphere(gz_only, 0.1, vec4::ONE);

    for idx in 0..3 {}
    query(a: &User, b: &CfgHost).for_each(|c| {
        let _x = c.a.val;
    });
    query(o: ?&mut OptC).for_each(|c| {
        if let Some(ov) = c.o {
            let _ok = c.o.is_none();
        }
    });

    spawn { User {} };
    spawn { GenComp {} };
    query(u: Entity).with<User>().for_each(|c| {
        add_relation<Link>(c.u, c.u);
        remove_relation<Link>(c.u, c.u);
        query(g: &GenComp).entity(c.u).for_each(|c2| {
            let _gv = c2.g.v;
        });
    });

    let ex = AppExit { code: 0_u8 };
    send(ex);
}

sys ping_send_sys {
    if in_state(Phase::Active) {
        send(Ping { pts: 1 });
    }
}

sys ping_read_sys {
    let m1 = messages<Ping>().count();
    let m2 = messages<Ping>().count();
    let _mt = m1 + m2;
}

on Coll(ev, target: Entity) {
    let _e = ev.entity + ev.event_target;
    let _t = target;
}

schedule Update {
    set DynUpdate { keyword_and_expr_sys },
    chain PingChain { ping_send_sys, ping_read_sys },
}
"#;
    transpile_and_compile_rustc("transpiler_edge_matrix", src, "");
}
