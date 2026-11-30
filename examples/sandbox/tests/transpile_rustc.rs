//! `rustc --crate-type lib --edition 2024 -D warnings` compilation gate for transpiled `.kratu` scripts.
//!
//! # Intent
//! Prove that `kratu::transpile_rust` emits valid, warning-free Bevy `0.20.1` Rust across
//! `hologram_field`, all 28 canonical `features/`/`combined/`/`stress/` examples,
//! `test::{edge, regressions, iter4}`, and Rust-2024 keyword-collision / transpiler edge-case fixtures.
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use kratu::mir::MirType;
use kratu::{HostFnSig, HostSchema};

struct DepsPaths {
    deps_dir: PathBuf,
    bevy_rlib: PathBuf,
    kalpa_sync_rlib: PathBuf,
    kalpa_abi_rlib: PathBuf,
    avian3d_rlib: PathBuf,
    kalpa_avian3d_rlib: PathBuf,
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
        let avian_candidates = all_rlibs(&deps_dir, "libavian3d-");
        let kalpa_avian_candidates = all_rlibs(&deps_dir, "libkalpa_avian3d-");
        assert!(!bevy_candidates.is_empty(), "missing libbevy-*.rlib");
        assert!(!sync_candidates.is_empty(), "missing libkalpa_sync-*.rlib");
        assert!(!abi_candidates.is_empty(), "missing libkalpa_abi-*.rlib");
        assert!(!avian_candidates.is_empty(), "missing libavian3d-*.rlib");
        assert!(
            !kalpa_avian_candidates.is_empty(),
            "missing libkalpa_avian3d-*.rlib"
        );

        let probe_dir = std::env::temp_dir().join(format!("kalpa_abi_probe_{}", std::process::id()));
        fs::create_dir_all(&probe_dir).expect("mkdir probe");
        let probe_rs = probe_dir.join("probe.rs");
        let probe_rmeta = probe_dir.join("libprobe.rmeta");
        fs::write(
            &probe_rs,
            "use bevy::prelude::*;\nuse kalpa_sync::{KalpaSyncPlugin, ShaderUniforms, SurfaceAssets, UiButton};\nuse kalpa_abi::InlineStr;\npub fn p(mut q: Query<&mut ShaderUniforms>, _b: UiButton) -> (Vec3, SurfaceAssets) { let _ = &mut q; (Vec3::ZERO, SurfaceAssets { frag_shader: InlineStr::<128>::new(), ..Default::default() }) }\npub fn build_probe(app: &mut App) { app.add_plugins(KalpaSyncPlugin); }\n",
        )
        .expect("write probe");

        let mut matched: Option<(PathBuf, PathBuf, PathBuf)> = None;
        'outer: for sync_rlib in sync_candidates.iter().take(12) {
            for bevy_rlib in bevy_candidates.iter().take(12) {
                for abi_rlib in abi_candidates.iter().take(6) {
                    let out = Command::new("rustc")
                        .args([
                            "--crate-type",
                            "lib",
                            "--edition",
                            "2024",
                            "--emit=metadata",
                            "-L",
                        ])
                        .arg(format!("dependency={}", deps_dir.display()))
                        .arg("--extern")
                        .arg(format!("bevy={}", bevy_rlib.display()))
                        .arg("--extern")
                        .arg(format!("kalpa_sync={}", sync_rlib.display()))
                        .arg("--extern")
                        .arg(format!("kalpa_abi={}", abi_rlib.display()))
                        .arg(&probe_rs)
                        .arg("-o")
                        .arg(&probe_rmeta)
                        .output();
                    if let Ok(o) = out {
                        if o.status.success() {
                            matched = Some((bevy_rlib.clone(), sync_rlib.clone(), abi_rlib.clone()));
                            break 'outer;
                        }
                        let stderr = String::from_utf8_lossy(&o.stderr);
                        if stderr.contains("SurfaceAssets") || stderr.contains("UiButton") {
                            break;
                        }
                    }
                }
            }
        }

        let (bevy_rlib, kalpa_sync_rlib, kalpa_abi_rlib) = matched.unwrap_or_else(|| {
            (
                bevy_candidates[0].clone(),
                sync_candidates[0].clone(),
                abi_candidates[0].clone(),
            )
        });

        let avian_probe_rs = probe_dir.join("avian_probe.rs");
        fs::write(
            &avian_probe_rs,
            "use avian3d::prelude::*;\nuse kalpa_avian3d::CollisionHit;\npub fn p(_s: PhysicsSystems, _c: CollisionHit) {}\n",
        )
        .expect("write avian probe");
        let mut matched_avian: Option<(PathBuf, PathBuf)> = None;
        'avian_outer: for kalpa_avian_rlib in kalpa_avian_candidates.iter().take(12) {
            for avian_rlib in avian_candidates.iter().take(12) {
                let ok = Command::new("rustc")
                    .args([
                        "--crate-type",
                        "lib",
                        "--edition",
                        "2024",
                        "--emit=metadata",
                        "-L",
                    ])
                    .arg(format!("dependency={}", deps_dir.display()))
                    .arg("--extern")
                    .arg(format!("bevy={}", bevy_rlib.display()))
                    .arg("--extern")
                    .arg(format!("avian3d={}", avian_rlib.display()))
                    .arg("--extern")
                    .arg(format!("kalpa_avian3d={}", kalpa_avian_rlib.display()))
                    .arg(&avian_probe_rs)
                    .arg("-o")
                    .arg(&probe_rmeta)
                    .output()
                    .is_ok_and(|o| o.status.success());
                if ok {
                    matched_avian = Some((avian_rlib.clone(), kalpa_avian_rlib.clone()));
                    break 'avian_outer;
                }
            }
        }
        let (avian3d_rlib, kalpa_avian3d_rlib) = matched_avian.unwrap_or_else(|| {
            (avian_candidates[0].clone(), kalpa_avian_candidates[0].clone())
        });
        let _ = fs::remove_dir_all(&probe_dir);

        DepsPaths {
            deps_dir,
            bevy_rlib,
            kalpa_sync_rlib,
            kalpa_abi_rlib,
            avian3d_rlib,
            kalpa_avian3d_rlib,
        }
    })
}

fn manifest_host_schema() -> HostSchema {
    let json = include_str!("../../../.kalpa/schema_manifest.json");
    let mut schema = HostSchema::from_manifest_json(json).expect("parse schema_manifest.json");
    schema.extern_fns.push(HostFnSig {
        path: "noise::fbm3".into(),
        symbol: "noise_fbm3".into(),
        params: vec![MirType::Vec3, MirType::U32],
        ret: MirType::F32,
        ..HostFnSig::default()
    });
    schema.extern_systems.push("host::sync_bounds".into());
    schema
}

fn compile_rust_deny_warnings_result(label: &str, rust_src: &str) -> Result<(), String> {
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
        .arg("--extern")
        .arg(format!("avian3d={}", deps.avian3d_rlib.display()))
        .arg("--extern")
        .arg(format!("kalpa_avian3d={}", deps.kalpa_avian3d_rlib.display()))
        .arg(&rs_path)
        .arg("-o")
        .arg(&rlib_path)
        .output()
        .expect("invoke rustc");

    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&rlib_path);

    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "rustc --crate-type lib --edition 2024 -D warnings failed for `{label}`:\n{}\n--- source ---\n{}",
            String::from_utf8_lossy(&out.stderr),
            rust_src
        ))
    }
}

fn transpile_and_compile_rustc_result(
    label: &str,
    kratu_src: &str,
    preamble: &str,
) -> Result<(), String> {
    let schema = manifest_host_schema();
    let parsed = kratu::parse(kratu_src);
    if !parsed.diagnostics.is_empty() {
        return Err(format!("{label} parse errors: {:?}", parsed.diagnostics));
    }
    let mir = kratu::analyze(&parsed, &schema)
        .map_err(|e| format!("{label} analyze failed: {e:#?}"))?;
    let rust = kratu::transpile_rust(&mir)
        .map_err(|e| format!("{label} transpile_rust failed: {e}"))?;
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
    compile_rust_deny_warnings_result(label, &full)
}

fn transpile_and_compile_rustc(label: &str, kratu_src: &str, preamble: &str) {
    if let Err(msg) = transpile_and_compile_rustc_result(label, kratu_src, preamble) {
        panic!("{msg}");
    }
}

#[test]
fn rustc_compiles_hologram_field_and_canonical_examples_with_deny_warnings() {
    let mut failures = Vec::new();
    let hologram_src = include_str!("fixtures/hologram_field.kratu");
    let noise_mod = "pub mod noise { pub fn fbm3(p: bevy::math::Vec3, octaves: u32) -> f32 { (p.x + p.z) * 0.25 + octaves as f32 * 0.05 } }";
    if let Err(err) = transpile_and_compile_rustc_result("hologram_field", hologram_src, noise_mod) {
        failures.push(err);
    }

    let canonical_scripts: [(&str, &str); 28] = [
        ("01_ecs_queries", include_str!("../assets/scripts/features/01_ecs_queries.kratu")),
        ("02_prefabs_hierarchy", include_str!("../assets/scripts/features/02_prefabs_hierarchy.kratu")),
        ("03_states_fsm", include_str!("../assets/scripts/features/03_states_fsm.kratu")),
        ("04_events_messages", include_str!("../assets/scripts/features/04_events_messages.kratu")),
        ("05_parallel_simd", include_str!("../assets/scripts/features/05_parallel_simd.kratu")),
        ("06_3d_pbr_camera", include_str!("../assets/scripts/features/06_3d_pbr_camera.kratu")),
        ("07_custom_shaders", include_str!("../assets/scripts/features/07_custom_shaders.kratu")),
        ("08_2d_sprites_text", include_str!("../assets/scripts/features/08_2d_sprites_text.kratu")),
        ("09_audio_input_picking", include_str!("../assets/scripts/features/09_audio_input_picking.kratu")),
        ("10_physics_avian3d", include_str!("../assets/scripts/features/10_physics_avian3d.kratu")),
        ("11_ui_layout", include_str!("../assets/scripts/features/11_ui_layout.kratu")),
        ("12_feathers_widgets", include_str!("../assets/scripts/features/12_feathers_widgets.kratu")),
        ("13_modules_export", include_str!("../assets/scripts/features/13_modules_export.kratu")),
        ("13_modules_consumer", include_str!("../assets/scripts/features/13_modules_consumer.kratu")),
        ("14_gltf_animation", include_str!("../assets/scripts/features/14_gltf_animation.kratu")),
        ("physics_ui_sandbox", include_str!("../assets/scripts/combined/physics_ui_sandbox.kratu")),
        ("tactical_fsm_hud", include_str!("../assets/scripts/combined/tactical_fsm_hud.kratu")),
        ("arcade_2d_shader_audio", include_str!("../assets/scripts/combined/arcade_2d_shader_audio.kratu")),
        ("multi_module_world_core", include_str!("../assets/scripts/combined/multi_module_world_core.kratu")),
        ("multi_module_world_fx", include_str!("../assets/scripts/combined/multi_module_world_fx.kratu")),
        ("multi_module_world_ui", include_str!("../assets/scripts/combined/multi_module_world_ui.kratu")),
        ("stress_par_swarm", include_str!("../assets/scripts/stress/stress_par_swarm.kratu")),
        ("stress_cmd_churn", include_str!("../assets/scripts/stress/stress_cmd_churn.kratu")),
        ("stress_observer_cascade", include_str!("../assets/scripts/stress/stress_observer_cascade.kratu")),
        ("stress_material_sync_cow", include_str!("../assets/scripts/stress/stress_material_sync_cow.kratu")),
        ("stress_physics_queries", include_str!("../assets/scripts/stress/stress_physics_queries.kratu")),
        ("stress_compiler_mega", include_str!("../assets/scripts/stress/stress_compiler_mega.kratu")),
        ("stress_hotreload_lifecycle", include_str!("../assets/scripts/stress/stress_hotreload_lifecycle.kratu")),
    ];

    for (name, src) in canonical_scripts {
        if let Err(err) = transpile_and_compile_rustc_result(name, src, "") {
            failures.push(err);
        }
    }
    assert!(
        failures.is_empty(),
        "{} script(s) failed rustc -D warnings:\n{}",
        failures.len(),
        failures.join("\n====================\n")
    );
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
extern component Transform, EntityName, GlobalTransform, SurfaceAssets;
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
    query(
        ro: Option<&User>,
        o: ?&mut OptC,
        gtf: Option<&GlobalTransform>,
        nm: Option<&EntityName>,
        sa: Option<&mut SurfaceAssets>,
    ).for_each(|c| {
        if c.ro.is_some() {
            let _v = c.ro.val;
            let _copy_ro = c.ro;
            let _unwrapped_ok = _copy_ro.is_some();
        }
        if c.o.is_some() {
            c.o.v = c.o.v + 1.0;
            let _r = c.o.v;
            let _copy_o = c.o;
            if let Some(ov) = c.o {
                let _val = ov;
                let _copy_in_let = c.o;
                let _ = ov.v;
            }
            let _ok = c.o.is_some();
        }
        if let Some(ov) = c.o {
            let _ok = c.o.is_none();
            let _ = ov.v;
        }
        if c.nm.is_some() {
            let _copy_nm = c.nm;
            spawn_batch(0_u32..1_u32, |_i| {
                EntityName("from_batch"),
            });
        }
        if c.sa.is_some() {
            let _copy_sa = c.sa;
            let _ = c.sa.tex_paths[0];
        }
        if c.gtf.is_some() && c.gtf.up().y > 0.0 {
            let _f = c.gtf.forward();
            let _t = c.gtf.translation();
            let _r = c.gtf.right();
        }
        if (c.ro.is_some()) && c.o.is_some() && c.ro.val > 0.0 {
            let _sum = c.ro.val + c.o.v;
        }
        let _and_expr = c.ro.is_some() && c.ro.val > 0.0;
    });
    let _flt_cnt = query(ro: Option<&User>).filter(|q| q.ro.is_some() && q.ro.val > 0.0).count();
    let _any_ok = query(ro: Option<&User>).any(|q| q.ro.is_some() && q.ro.val > 0.0);

    let flag = true;
    query(
        e: Entity,
        ro: Option<&User>,
        o: ?&mut OptC,
        nm: Option<&EntityName>,
    ).for_each(|c| {
        match c.ro {
            Some(v) => { let _vx = v.val; }
            None => {}
        }
        match c.ro {
            Some(v) => { let _unused_arm = 1; }
            None => {}
        }
        let _m_expr = match c.ro { Some(v) => v.val, None => 0.0 };
        let _m_expr_unused = match c.ro { Some(v) => 1.0, None => 0.0 };
        match c.ro {
            Some(_) => { let _w = 1; }
            None => {}
        }
        match c.o {
            Some(v) => { let _ov = v.v; }
            None => {}
        }
        if let Some(v) = (c.ro) {
            let _px = v.val;
        }
        let copy_ro = c.ro;
        if c.ro == None || c.ro != None || c.ro == copy_ro {
            let _eq_hit = 1;
        }
        if let Some(v) = c.ro {
            if c.ro == Some(v) {
                let _eq_some_hit = 1;
            }
        }
        let _and_if = c.ro.is_some() && if flag { let tmp = c.ro.val; tmp > 0.0 } else { false };
        let _and_match = c.ro.is_some() && match flag { true => c.ro.val > 0.0, false => false };
        let _and_query = c.ro.is_some() && query(g: &GenComp).entity(c.e).any(|g| g.g.v > c.ro.val);
        spawn_batch(0_u32..2_u32, |_i| {
            OptC { v: if c.ro.is_some() { 1.0 } else { 0.0 } },
        });
        if c.ro.is_some() {
            spawn_batch(0_u32..1_u32, |_i| {
                OptC { v: if c.ro.is_some() { c.ro.val } else { 0.0 } },
            });
        }
        if c.nm.is_some() {
            spawn_batch(0_u32..1_u32, |_i| {
                EntityName(c.nm.value),
            });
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

#[test]
fn rustc_compiles_m1_iter5_opt_nested_pat_clone_only_and_spawn_batch() {
    let no_inlinestr_src = r#"
module test::m1_iter5_no_inlinestr;
use kalpa::prelude;

sys check_opt_eq_no_inlinestr() {
    query(
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
        ms: Option<&MeshSource>,
    ).for_each(|c| {
        let _copy_nm = c.nm;
        let _a = c.nm == None;
        let _b = c.nm == _copy_nm;
        let _copy_sa = c.sa;
        let _c = c.sa == None;
        let _d = c.sa == _copy_sa;
        let _copy_ms = c.ms;
        let _e = c.ms == None;
        let _f = c.ms == _copy_ms;
    });
}

schedule Update { check_opt_eq_no_inlinestr }
"#;
    let mir_no_istr = kratu::analyze(&kratu::parse(no_inlinestr_src), &manifest_host_schema())
        .expect("analyze no_inlinestr");
    let rust_no_istr = kratu::transpile_rust(&mir_no_istr).expect("transpile no_inlinestr");
    assert!(
        !rust_no_istr.contains("InlineStr"),
        "unexpected InlineStr import/usage:\n{rust_no_istr}"
    );
    transpile_and_compile_rustc("m1_iter5_no_inlinestr", no_inlinestr_src, "");

    let iter5_src = r#"
module test::m1_iter5_matrix;
use kalpa::prelude;

component OptC { x: f32 = 0.0 }
component ReqTarget { x: f32 = 0.0 }
fsm Mode for entity { @default Idle, Active }

sys check_iter5() {
    query(
        mc: Option<&Mode>,
        ch: Option<&ChildOf>,
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
        req_nm: &EntityName,
        req_ch: &ChildOf,
    ).with<ReqTarget>().for_each(|c| {
        let _req_nm_copy = c.req_nm;
        let _req_ch_copy = c.req_ch;
        let _req_ch_eq = c.req_ch == _req_ch_copy;
        match c.mc {
            Some(Mode::Active) => { let _a = 1; }
            Some(Mode::Idle) => { let _b = 2; }
            None => {}
        }
        let _m_enum = match c.mc {
            Some(Mode::Active) => 10,
            Some(Mode::Idle) => 20,
            None => 0,
        };
        match c.mc {
            Some(Mode::Active) => { let _a = 1; }
            Some(Mode::Idle) => { let _b = 2; }
            None => {}
            _ => {}
        }
        let ob: Option<bool> = Some(true);
        let _mb = match ob {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        };
        let oi: Option<i32> = Some(7);
        let _mi = match oi {
            Some(7) => 10,
            Some(_) => 20,
            None => 0,
        };

        let cc = c.ch;
        let _c1 = c.ch == None;
        let _c2 = c.ch == cc;
        match c.ch {
            Some(v) => { let _p = v.parent; }
            None => {}
        }
        if let Some(v) = (c.ch) {
            let _p2 = v.parent;
        }

        spawn_batch(0_u32..1_u32, |_i| {
            EntityName(if c.nm.is_some() { c.nm.value } else { "def" }),
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match c.nm { Some(_v) => 1.0, None => 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.sa.is_some() { 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match c.ch { Some(_v) => 1.0, None => 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.nm.is_some() { let _copy_nm = c.nm; 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.ch.is_some() { let _copy_ch = c.ch; 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.sa.is_some() { let _copy_sa = c.sa; 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.nm.is_some() && c.nm.value == "hero" { 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if let Some(v) = (c.ch) { 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            EntityName(if true { let _copy_req = c.req_nm; c.req_nm.value } else { c.req_nm.value }),
        });
    });
}

schedule Update { check_iter5 }
"#;
    transpile_and_compile_rustc("m1_iter5_matrix", iter5_src, "");
}

#[test]
fn rustc_compiles_m1_iter6_clone_only_locals_option_methods_and_spawn_batch() {
    let iter6_src = r#"
module test::m1_iter6_clone_only_locals;
use kalpa::prelude;

component OptC { x: f32 = 0.0 }
component ReqTarget { x: f32 = 0.0 }

sys check_iter6() {
    query(
        e: Entity,
        ch: Option<&ChildOf>,
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
        req_nm: &EntityName,
        req_ch: &ChildOf,
    ).with<ReqTarget>().for_each(|c| {
        // 1. match cc { ... } followed by cc == None
        let cc1 = c.ch;
        let _p1 = match cc1 { Some(v) => v.parent, None => c.e };
        let _b1 = cc1 == None;

        // 2. if let Some(v) = cc { ... } followed by cc == None
        let cc2 = c.ch;
        if let Some(v) = cc2 {
            let _p2 = v.parent;
        }
        let _b2 = cc2 == None;

        // 3. cc.unwrap_or(...) followed by cc.is_some() / cc.is_none()
        let cc3 = c.ch;
        let _u3 = cc3.unwrap_or(c.req_ch);
        let _s3 = cc3.is_some();
        let _n3 = cc3.is_none();

        // 4. Clone-only locals reused inside a for loop & copied again
        let cc4 = c.ch;
        let nn4 = c.req_nm;
        let rc4 = c.req_ch;
        let cc4_copy = cc4;
        let nn4_copy = nn4;
        let rc4_copy = rc4;
        let _eq_cc = cc4 == cc4_copy;
        let _eq_nn = nn4 == nn4_copy;
        let _eq_rc = rc4 == rc4_copy;
        for _i in 0..2 {
            let _p4 = match cc4 { Some(v) => v.parent, None => c.e };
            let _n4 = nn4;
            let _r4 = rc4;
        }

        // 5. spawn_batch capturing Clone-only locals cc / rn / sa and reusing them afterward
        let cc5 = c.ch;
        let rn5 = c.req_nm;
        let sa5 = c.sa;
        let nm5 = c.nm;
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match cc5 { Some(_v) => 1.0, None => 0.0 } },
            OptC { x: { let _copy = rn5; if sa5.is_some() && nm5.is_some() { 1.0 } else { 0.0 } } },
        });
        let _after_cc5 = cc5 == None;
        let _after_rn5 = rn5;
        let _after_sa5 = sa5 == None;
        let _after_nm5 = nm5 == None;
    });

    // 6. AppExit local sent twice (and read after send)
    let ex = AppExit { code: 0_u8 };
    send(ex);
    send(ex);
    let _code = ex.code;
}

schedule Update { check_iter6 }
"#;
    let mir = kratu::analyze(&kratu::parse(iter6_src), &manifest_host_schema())
        .expect("analyze iter6_clone_only_locals");
    let rust = kratu::transpile_rust(&mir).expect("transpile iter6_clone_only_locals");
    assert!(rust.contains("cc3.is_some()"), "{rust}");
    assert!(rust.contains("cc3.is_none()"), "{rust}");
    assert!(rust.contains("cc3.clone().unwrap_or("), "{rust}");
    assert!(rust.contains("app_exit_events.write(ex.clone())"), "{rust}");
    transpile_and_compile_rustc("m1_iter6_clone_only_locals", iter6_src, "");
}

#[test]
fn rustc_compiles_m2_destructured_single_let_else_and_tuples_with_deny_warnings() {
    let m2_src = r#"
module m2::rustc_parity;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { dx: f32 = 1.0 }
component Shield { hp: f32 = 10.0 }
tag Hero;
message TickMsg { val: i32 = 1 }
resource Out { total: f32 = 0.0, msg_sum: i32 = 0 }

fsm BossFsm for entity query(p: &Pos, sh: ?&Shield) {
    @default Idle,
    Active,
    transition Idle -> Active when |(p, _)| p.x > 0.0 do |(_, s)| {
        if s.is_some() {
            info!("boss active");
        }
    };
}

fn sum_pair(pair: (f32, f32)) -> f32 {
    let (a, b) = pair;
    a + b
}

sys m2_native_single(out: &mut Out) {
    let hero_pos = single(p: &Pos).with<Hero>();
    if let Some(hp) = hero_pos {
        out.total += hp.x;
    }
}

sys m2_all(out: &mut Out) {
    // 1. Native Option<Single<D, F>> (Copy scalar/struct, Clone-only EntityName, Option<&T>, multi-term inside loop)
    let hero_pos = single(p: &Pos).with<Hero>();
    if let Some(hp) = hero_pos {
        out.total += hp.x;
    }

    let hero_name = single(nm: &EntityName).with<Hero>();
    if let Some(n) = hero_name {
        let _len = n.value.len();
    }

    for _i in 0..2 {
        let Some((ent, nm, sh)) = single(e: Entity, nm: &EntityName, sh: ?&Shield).with<Hero>() else {
            continue;
        };
        let _ = (ent, nm.value.len(), sh.is_some());
        break;
    }

    // 2. Fallback Query<D, F> mode (.named + .filter) + let ... else
    let Some(named_p) = single(p: &Pos).named("boss").filter(|(p,)| p.y >= 0.0) else {
        return;
    };

    // 3. Fallback ParamSet mode (overlapping write query on &mut Pos + single on &Pos)
    query(p: &mut Pos, v: &Vel).update(|(p, v)| {
        p.x += v.dx;
    });
    let Some((p_after, _)) = single(p: &Pos, nm: &EntityName) else {
        return;
    };

    // 4. Single-term |(tf)| / |(tf,)| destructuring + reduce + message reduce + tuple match
    query(tf: &mut Transform).for_each(|(tf)| {
        let _ = tf.translation.x;
    });
    out.total += sum_pair((named_p.x, p_after.y));
    out.msg_sum = messages<TickMsg>().reduce(0, |acc, (m,)| acc + m.val);

    let tup: (bool, i32) = (true, 4);
    let (flag, num) = tup;
    let mut acc = num;
    if flag {
        acc += 1;
    }
    let _ = acc;
}

schedule FixedUpdate { BossFsm, m2_native_single, m2_all }
"#;
    let mir = kratu::analyze(&kratu::parse(m2_src), &manifest_host_schema())
        .expect("analyze m2_rustc_parity");
    let rust = kratu::transpile_rust(&mir).expect("transpile m2_rustc_parity");
    assert!(rust.contains("Option<Single<&Pos, With<Hero>>>"), "{rust}");
    assert!(rust.contains("Option<Single<&Name, With<Hero>>>"), "{rust}");
    assert!(
        rust.contains("Option<Single<(Entity, &Name, Option<&Shield>), With<Hero>>>"),
        "{rust}"
    );
    assert!(
        rust.contains("ParamSet<("),
        "expected ParamSet fallback:\n{rust}"
    );
    assert!(!rust.contains("|(tf)|"), "{rust}");
    assert!(!rust.contains("|(mut tf)|"), "{rust}");
    transpile_and_compile_rustc("m2_rustc_parity", m2_src, "");
}

#[test]
fn rustc_compiles_m2_iter2_edge_regressions_with_deny_warnings() {
    let iter2_src = r#"
module m2::iter2_rustc_parity;
use kalpa::prelude;

enum Phase { Alpha, Beta }

fn take_paren(x: (f32)) -> (f32,) {
    (x,)
}

sys m2_iter2_checks() {
    // Fix 1: `Some((x))` and `let (a) = 42.0;`
    let (a) = 42.0;
    let (a1,) = take_paren(a);
    let o: Option<i32> = Some(3);
    let x = match o {
        Some((v)) => v,
        None => 0,
    };

    // Fix 2: Exhaustive `(Option<bool>, bool)`, `((bool, bool), bool)`, `(Enum, bool)`
    let m1 = match (Some(true), false) {
        (Some(true), true) => 1,
        (Some(false), true) => 2,
        (Some(true), false) => 3,
        (Some(false), false) => 4,
        (None, _) => 0,
    };
    let m2 = match ((true, true), false) {
        ((true, _), _) => 1,
        ((false, _), _) => 2,
    };
    let m3 = match (Phase::Alpha, true) {
        (Phase::Alpha, true) => 1,
        (Phase::Alpha, false) => 2,
        (Phase::Beta, true) => 3,
        (Phase::Beta, false) => 4,
    };

    // Fix 3: `let None = o else { return; };`
    let None = o else {
        let _ = (a1, x, m1, m2, m3);
        return;
    };

    // Fix 4: narrowed destructured `Option<&GlobalTransform>` `.forward()`
    query(gtf: Option<&GlobalTransform>).for_each(|(gtf)| {
        if gtf.is_some() {
            let _f = gtf.forward();
        }
    });

    // Fix 5: `let () = ();`, `(f32)` type, irrefutable `let (a, b) = (1, 2) else { return; };`
    let () = ();
    let () = () else {
        return;
    };
    let (ia, ib) = (1, 2) else {
        return;
    };
    let _sum = ia + ib;
}

schedule Update { m2_iter2_checks }
"#;
    transpile_and_compile_rustc("m2_iter2_rustc_parity", iter2_src, "");
}

#[test]
fn rustc_compiles_m2_iter3_paren_tuple_patterns_and_exhaustive_wildcard_strip_with_deny_warnings() {
    let iter3_src = r#"
module m2::iter3_rustc_parity;
use kalpa::prelude;

enum TagKind { Alpha, Beta }
resource Out { sum: i32 = 0 }

fn eval_paren_tuple(x: (bool, bool)) -> i32 {
    match x {
        ((true, true)) => 1,
        ((true, false)) => 2,
        ((false, _)) => 3,
    }
}

sys m2_iter3_checks(out: &mut Out) {
    // 1. Parenthesized multi-element tuple pattern & parenthesized binding
    let ((p, q)) = (10, 20);
    let (pair) = (30, 40);
    let (r, s) = pair;
    let m1 = eval_paren_tuple((true, false));

    // 2. Exhaustive tuple & unit match with trailing `_ => {}` (must strip `_ => {}` for -D warnings)
    let mut r_stmt = 0;
    let b_pair = (true, false);
    match b_pair {
        (true, true) => { r_stmt = 1; }
        (true, false) => { r_stmt = 2; }
        (false, _) => { r_stmt = 3; }
        _ => {}
    }

    let mut r_opt = 0;
    let opt_pair: (Option<bool>, bool) = (Some(true), false);
    match opt_pair {
        (Some(true), _) => { r_opt = 1; }
        (Some(false), true) => { r_opt = 2; }
        (Some(false), false) => { r_opt = 3; }
        (None, _) => { r_opt = 4; }
        _ => {}
    }

    let mut r_enum = 0;
    let enum_pair: (TagKind, bool) = (TagKind::Alpha, true);
    match enum_pair {
        (TagKind::Alpha, _) => { r_enum = 10; }
        (TagKind::Beta, true) => { r_enum = 20; }
        (TagKind::Beta, false) => { r_enum = 30; }
        _ => {}
    }

    let mut r_unit = 0;
    let u = ();
    match u {
        () => { r_unit = 5; }
        _ => {}
    }

    out.sum = p + q + r + s + m1 + r_stmt + r_opt + r_enum + r_unit;
}

schedule Update { m2_iter3_checks }
"#;
    transpile_and_compile_rustc("m2_iter3_rustc_parity", iter3_src, "");
}

#[test]
fn rustc_compiles_m2_iter4_exhaustive_match_prefix_and_unused_assignments_with_deny_warnings() {
    let iter4_src = r#"
module m2::iter4_rustc_parity;
use kalpa::prelude;

resource Out { r: i32 = 0, expr_r: i32 = 0, stmt_r: i32 = 0, acc: i32 = 0, if_acc: i32 = 0 }

sys m2_iter4_checks(out: &mut Out) {
    let x = (true, false);

    // 1. MatchExpr with trailing `_ => 0` after exhaustive tuple prefix
    let r_expr: i32 = match x {
        (true, true) => 1,
        (true, false) => 2,
        (false, _) => 3,
        _ => 0,
    };
    out.expr_r = r_expr;

    // 2. Match stmt with non-empty trailing `_ => { r = 99; }` after exhaustive prefix
    let mut r_stmt = 0;
    match x {
        (true, true) => { r_stmt = 1; }
        (true, false) => { r_stmt = 2; }
        (false, _) => { r_stmt = 3; }
        _ => { r_stmt = 99; }
    }
    out.stmt_r = r_stmt;

    // 3. `let mut acc = 0; let _u: () = match ...` overwriting `acc` in every reachable arm
    let mut acc = 0;
    let _u: () = match x {
        (true, true) => { acc = 1; },
        (true, false) => { acc = 2; },
        (false, _) => { acc = 3; },
        _ => {},
    };
    out.acc = acc;

    // 3b. `let mut if_acc = 0; let _v: i32 = if ...` overwriting `if_acc` in both branches
    let (xb, _) = x;
    let mut if_acc = 0;
    let _v: i32 = if xb {
        if_acc = 10;
        1
    } else {
        if_acc = 20;
        2
    };
    out.if_acc = if_acc;

    // 4. `let mut r = 0;` with diverging `(false, _) => { return; }` arm
    let mut r = 0;
    match x {
        (true, true) => { r = 1; }
        (true, false) => { r = 2; }
        (false, _) => { return; }
        _ => {}
    }
    out.r = r;
}

schedule Update { m2_iter4_checks }
"#;
    transpile_and_compile_rustc("m2_iter4_rustc_parity", iter4_src, "");
}

#[test]
fn rustc_compiles_m2_iter5_middle_unreachable_match_let_else_and_inner_shadow_with_deny_warnings() {
    let iter5_src = r#"
module m2::iter5_rustc_parity;
use kalpa::prelude;

resource Out {
    m_tup: i32 = 0,
    m_opt: i32 = 0,
    m_stmt: i32 = 0,
    le_out: i32 = 0,
    sh_inner: i32 = 0,
    sh_out: i32 = 0,
}

sys m2_iter5_checks(out: &mut Out) {
    let x = (true, false);
    let xb = true;
    let opt_b: Option<bool> = Some(false);
    let opt_i: Option<i32> = Some(7);

    // 1. Middle unreachable arm in tuple MatchExpr before exhaustiveness completes
    let m_tup: i32 = match x {
        (true, _) => 1,
        (true, false) => 2,
        (false, _) => 3,
    };
    out.m_tup = m_tup;

    // 2. Middle unreachable arm in Option<bool> MatchExpr before None
    let m_opt: i32 = match opt_b {
        Some(true) => 1,
        Some(_) => 2,
        Some(false) => 3,
        None => 0,
    };
    out.m_opt = m_opt;

    // 3. Middle unreachable arm in statement Match
    let mut r_mid = 0;
    match x {
        (true, _) => { r_mid = 1; }
        (true, false) => { r_mid = 2; }
        (false, _) => { r_mid = 3; }
    }
    out.m_stmt = r_mid;

    // 4. WriteFlow through `let ... else` overwriting `r_le` in `else` + after `let ... else`
    let mut r_le = 0;
    let Some(v_le) = opt_i else {
        r_le = 99;
        out.le_out = r_le;
        return;
    };
    r_le = v_le;
    out.le_out = r_le;

    // 5. Inner `let` shadow in `if` arm + overwritten `else { r_sh = 2; }` before `r_sh = 3;`
    let mut r_sh = 0;
    if xb {
        let r_sh = 1;
        out.sh_inner = r_sh;
    } else {
        r_sh = 2;
    }
    r_sh = 3;
    out.sh_out = r_sh;
}

schedule Update { m2_iter5_checks }
"#;
    transpile_and_compile_rustc("m2_iter5_rustc_parity", iter5_src, "");
}

#[test]
fn rustc_compiles_m2_iter6_write_only_mut_shadow_let_pat_flow_and_cursor_shadow_with_deny_warnings()
{
    let iter6_src = r#"
module m2::iter6_rustc_parity;
use kalpa::prelude;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
component OuterComp { x: f32 = 1.0 }
resource Out {
    r: i32 = 0,
    a: i32 = 0,
    b: i32 = 0,
    c: i32 = 0,
    d: i32 = 0,
    e: i32 = 0,
    fx: f32 = 0.0,
}

sys m2_iter6_b6_b7(out: &mut Out) {
    // B6: write-only `mut r` sequentially written then shadowed
    let mut r1: i32 = 0;
    r1 = 1;
    let r1: i32 = 2;
    out.r = r1;

    // B7: write-only `mut r` written in both if/else branches then shadowed
    let mut r2: i32 = 0;
    if out.a > 0 {
        r2 = 1;
    } else {
        r2 = 2;
    }
    let r2: i32 = 3;
    out.b = r2;
}

sys m2_iter6_b5_b12(out: &mut Out) {
    // B5: MirStmt::LetPat RHS if/else assignment overwritten after LetPat
    let mut r5: i32 = 0;
    let (a5, b5) = if out.r > 0 {
        (1, 2)
    } else {
        r5 = 2;
        (3, 4)
    };
    r5 = 3;
    out.c = r5 + a5 + b5;

    // B12: MirStmt::LetPat RHS match assignment overwritten after LetPat
    let mut r12: i32 = 0;
    let (a12, b12) = match out.a > 0 {
        true => { (1, 2) }
        false => {
            r12 = 5;
            (3, 4)
        }
    };
    r12 = 6;
    out.d = r12 + a12 + b12;
}

sys m2_iter6_b3_b11(out: &mut Out) {
    let opt1: Option<i32> = Some(10);
    let mut r3: i32 = 0;
    let Some(r3) = opt1 else {
        r3 = 99;
        out.a = r3;
        return;
    };
    out.e = r3;

    let opt2: Option<i32> = Some(20);
    let mut r11: i32 = 0;
    let Some(r11) = opt2 else {
        if out.a > 0 {
            r11 = 1;
            out.a = r11;
            return;
        } else {
            r11 = 2;
            out.a = r11;
            return;
        }
    };
    out.e += r11;
}

sys m2_iter6_b14_and_cursor_shadow(out: &mut Out) {
    let mut r14: i32 = 0;
    let Some(r14) = single(p: &OuterComp) else {
        r14 = 99;
        out.a = r14;
        return;
    };
    out.fx += r14.x;

    query(p: &OuterComp).for_each(|c| {
        let _before = c.p.x;
        if true {
            let c: PosVal = PosVal { x: 1.5, y: 2.5 };
            out.fx += c.x;
        }
        let c: PosVal = PosVal { x: 3.0, y: 4.0 };
        out.fx += c.y;
    });
}

schedule Update {
    m2_iter6_b6_b7,
    m2_iter6_b5_b12,
    m2_iter6_b3_b11,
    m2_iter6_b14_and_cursor_shadow,
}
"#;
    transpile_and_compile_rustc("m2_iter6_rustc_parity", iter6_src, "");
}

#[test]
fn rustc_compiles_m2_iter7_compound_shadow_writeflow_and_let_else_always_diverges_with_deny_warnings()
 {
    let iter7_src = r#"
module m2::iter7_rustc_parity;
use kalpa::prelude;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
resource Out {
    r: i32 = 0,
    a: i32 = 0,
    b: i32 = 0,
    c: i32 = 0,
    d: i32 = 0,
    e: i32 = 0,
    f: i32 = 0,
    fx: f32 = 0.0,
}

sys m2_iter7_e3_e3b(out: &mut Out) {
    // E3: compound assignment on unread mut local before shadow
    let mut r_e3: i32 = 0;
    r_e3 += 1;
    let r_e3: i32 = 2;
    out.r = r_e3;

    // E3b: compound field assignment on unread mut struct local before shadow
    let mut s_e3b: PosVal = PosVal { x: 0.0, y: 1.0 };
    s_e3b.x += 1.0;
    let s_e3b: i32 = 2;
    out.a = s_e3b;

    // E3c: read earlier, then compound-assigned right before shadow
    let mut r_e3c: i32 = 10;
    out.b = r_e3c;
    r_e3c += 5;
    let r_e3c: i32 = 20;
    out.c = r_e3c;

    let mut s_e3d: PosVal = PosVal { x: 3.0, y: 4.0 };
    out.fx = s_e3d.x;
    s_e3d.x += 1.0;
    let s_e3d: i32 = 7;
    out.d = s_e3d;
}

sys m2_iter7_e4_e5_e6_check_if_clean(out: &mut Out) {
    let opt: Option<i32> = Some(42);

    // E4: overwritten in then branch, shadowed in else branch
    let mut r4: i32 = 0;
    if out.a > 0 {
        r4 = 1;
        out.r = r4;
    } else {
        let r4: i32 = 2;
        out.a = r4;
    }

    // E5: overwritten in then branch, let-else shadowed in else branch
    let mut r5: i32 = 0;
    if out.a > 0 {
        r5 = 1;
        out.r = r5;
    } else {
        let Some(r5) = opt else { return; };
        out.a = r5;
    }

    // check_if_clean: overwritten in one-sided if, clean fallthrough at scope exit
    let mut r_clean: i32 = 0;
    if out.a > 0 {
        r_clean = 1;
        out.b = r_clean;
    }

    // E6: early return branch + let-else shadow afterwards
    let mut r6: i32 = 0;
    if out.a > 0 {
        r6 = 1;
        out.r = r6;
        return;
    }
    let Some(r6) = opt else { return; };
    out.a = r6;
}

sys m2_iter7_e8_e8b_p1_p2(out: &mut Out) {
    let opt: Option<i32> = Some(7);

    // E8: read, assigned, then shadowed by `let r`
    let mut r8: i32 = 0;
    out.a = r8;
    r8 = 1;
    let r8: i32 = 2;
    out.r = r8;

    // E8b: read, assigned, then shadowed by tuple `let (r, b)`
    let mut r8b: i32 = 0;
    out.a = r8b;
    r8b = 1;
    let (r8b, b8b) = (2_i32, 3_i32);
    out.b = r8b + b8b;

    // P1: assigned, then shadowed by `let Some(r) = opt else { return; };`
    let mut rp1: i32 = 0;
    if out.a > 0 {
        out.b = rp1;
    }
    rp1 = 1;
    let Some(rp1) = opt else { return; };
    out.c = rp1;

    // P2: `let Some(r) = opt else { if ... { r = 1; ... } return; };`
    let mut rp2: i32 = 0;
    let Some(rp2) = opt else {
        if out.a > 0 {
            rp2 = 1;
            out.a = rp2;
        }
        return;
    };
    out.d = rp2;

    // Partial if assign after read, exiting scope cleanly
    let mut r_part: i32 = 5;
    out.e = r_part;
    if out.a > 0 {
        r_part = 9;
    }
}

schedule Update {
    m2_iter7_e3_e3b,
    m2_iter7_e4_e5_e6_check_if_clean,
    m2_iter7_e8_e8b_p1_p2,
}
"#;
    transpile_and_compile_rustc("m2_iter7_rustc_parity", iter7_src, "");
}

#[test]
fn rustc_compiles_m2_iter8_always_diverges_for_overwritten_after_and_empty_plugin_with_deny_warnings()
 {
    let iter8_src = r#"
module m2::iter8_rustc_parity;
use kalpa::prelude;

component Pos { x: i32 = 0 }
resource Out {
    r: i32 = 0,
    a: i32 = 0,
    b: i32 = 0,
}

sys m2_iter8_adv1_to_adv9(out: &mut Out) {
    let opt: Option<i32> = Some(10);

    // Adv1: if branch assigns then returns
    let mut r1: i32 = 0;
    out.a = r1;
    if out.a > 0 {
        r1 = 1;
        return;
    }
    out.r = r1;

    // Adv1b: let...else assigns then returns
    let mut r1b: i32 = 0;
    out.a = r1b;
    let Some(x1b) = opt else {
        r1b = 1;
        return;
    };
    out.r = r1b + x1b;

    // Adv2: assign inside for loop then shadow
    let mut r2: i32 = 0;
    out.a = r2;
    for _i in 0..3 {
        r2 = 10;
    }
    let r2: i32 = 20;
    out.r = r2;

    // Adv5: let Some(r) = opt else { r = 99; return; };
    let mut r5: i32 = 0;
    out.a = r5;
    let Some(r5) = opt else {
        r5 = 99;
        return;
    };
    out.r = r5;

    // Adv7: compound assign inside for loop then shadow
    let mut r7: i32 = 0;
    out.a = r7;
    for _i in 0..3 {
        r7 += 1;
    }
    let r7: i32 = 20;
    out.r = r7;

    // Adv8: if assigns outer r, else shadows r, then reads outer r
    let mut r8: i32 = 0;
    if out.a > 0 {
        r8 = 1;
    } else {
        let r8: i32 = 2;
        out.a = r8;
    }
    out.r = r8;

    // for_shadow & match_shadow
    let mut rf: i32 = 5;
    for _i in 0..1 {
        let rf: i32 = 99;
        out.a = rf;
    }
    out.r = rf;

    let mut rm: i32 = 5;
    match out.a {
        0 => {
            let rm: i32 = 99;
            out.a = rm;
        }
        _ => {}
    }
    out.r = rm;

    // Adv9: match arm assigns then returns
    let mut r9: i32 = 0;
    out.a = r9;
    match out.a {
        1 => {
            r9 = 5;
            return;
        }
        _ => {
            out.r = r9;
        }
    }
}

sys m2_iter8_adv3_direct(out: &mut Out) {
    // Adv3: direct assign then return
    let mut r3: i32 = 0;
    out.a = r3;
    r3 = 1;
    return;
}

sys m2_iter8_adv3_and_loops(out: &mut Out) {
    // Adv3: direct assign then return
    let mut r3: i32 = 0;
    out.a = r3;
    if out.a > 100 {
        r3 = 1;
        return;
    }

    // p_for_read_before_assign_in_loop (reviewer_m2_7 Minor)
    let mut rp: i32 = 0;
    out.a = rp;
    for i in 0..3 {
        rp = i;
    }

    // F_break & F_cont: live loop reads after loop must still work cleanly
    let mut rb: i32 = 0;
    for i in 0..3 {
        if i == 1 {
            rb = 10;
            break;
        }
    }
    out.r = rb;

    let mut rc: i32 = 0;
    for i in 0..3 {
        if i == 1 {
            rc = 10;
            continue;
        }
    }
    out.b = rc;

    // Live loop read across iterations (prev = r; r = i;)
    let mut rl: i32 = 0;
    for i in 0..3 {
        let prev = rl;
        out.a = prev;
        rl = i;
    }

    // Query callback inner local assigned then return (lowered to continue)
    query(p: &Pos).for_each(|(p)| {
        let _px = p.x;
        let mut rq: i32 = 0;
        out.a = rq;
        rq = 1;
        return;
    });
}

schedule Update {
    m2_iter8_adv1_to_adv9,
    m2_iter8_adv3_direct,
    m2_iter8_adv3_and_loops,
}
"#;
    transpile_and_compile_rustc("m2_iter8_rustc_parity", iter8_src, "");

    let unscheduled_src = r#"
module m2::iter8_unscheduled;
use kalpa::prelude;

struct Pair { a: i32 = 1, b: i32 = 2 }

fn add_pair(p: Pair) -> i32 {
    p.a + p.b
}

sys unused_helper_sys {
    let _v = add_pair(Pair { a: 3, b: 4 });
}
"#;
    transpile_and_compile_rustc("m2_iter8_unscheduled_plugin", unscheduled_src, "");
}

#[test]
fn rustc_compiles_m2_iter9_let_else_for_continue_shadows_diverge_and_query_return_with_deny_warnings()
 {
    let iter9_src = r#"
module m2::iter9_rustc_parity;
use kalpa::prelude;

component Pos { x: i32 = 0 }
resource Out {
    r: i32 = 0,
    a: i32 = 0,
    b: i32 = 0,
}

sys m2_iter9_for_let_else_continue(o: &mut Out) {
    let opt: Option<i32> = None;
    let opt_pair: Option<(i32, i32)> = None;

    // B1: let...else continue in for loop then shadow
    let mut r1: i32 = 0;
    o.a = r1;
    for _i in 0..3 {
        let Some(x) = opt else {
            r1 = 1;
            continue;
        };
        o.b = x;
    }
    let r1: i32 = 20;
    o.r = r1;

    // B18: let...else binds tuple (shadowing r18 in happy path) and else continues in for
    let mut r18: i32 = 0;
    o.a = r18;
    for _i in 0..3 {
        let Some((r18, b)) = opt_pair else {
            r18 = 1;
            continue;
        };
        o.b = r18 + b;
    }
    let r18: i32 = 20;
    o.r = r18;

    // B2c: if assigns outer r2c, let...else returns, then shadow, then return
    let mut r2c: i32 = 0;
    o.a = r2c;
    if o.a > 0 {
        r2c = 5;
        let opt2: Option<i32> = None;
        let Some(x) = opt2 else { return; };
        let r2c: i32 = 20;
        o.b = r2c + x;
        return;
    }
    o.r = r2c;

    // B2c variant without trailing return in inner if (shadow inside same block + else returns)
    let mut r2c_no_ret: i32 = 0;
    o.a = r2c_no_ret;
    r2c_no_ret = 5;
    let Some(x2) = opt else { return; };
    let r2c_no_ret: i32 = 20;
    o.b = r2c_no_ret + x2;

    // B3c: nested if where one arm shadows then returns and other returns
    let mut r3c: i32 = 0;
    o.a = r3c;
    if o.a > 0 {
        r3c = 5;
        if o.a > 1 {
            let r3c: i32 = 1;
            o.b = r3c;
            return;
        } else {
            return;
        }
    }
    o.r = r3c;

    // B3d: nested match where one arm shadows then returns and other returns
    let mut r3d: i32 = 0;
    o.a = r3d;
    if o.a > 0 {
        r3d = 5;
        match o.a {
            1 => {
                let r3d: i32 = 1;
                o.b = r3d;
                return;
            }
            _ => {
                return;
            }
        }
    }
    o.r = r3d;

    // B3d variant: match arm pattern binds r3m then returns
    let mut r3m: i32 = 0;
    o.a = r3m;
    if o.a > 0 {
        r3m = 5;
        match opt {
            Some(r3m) => {
                o.b = r3m;
                return;
            }
            None => {
                return;
            }
        }
    }
    o.r = r3m;

    // query_outer_assign_return_then_shadow (reviewer_m2_8 Minor)
    let mut rq: i32 = 0;
    o.a = rq;
    query(p: &Pos).for_each(|(p)| {
        let _ = p.x;
        rq = 10;
        return;
    });
    let rq: i32 = 20;
    o.r = rq;

    // Live read inside for loop must still preserve outer read across iterations
    let mut r_live: i32 = 0;
    for i in 0..3 {
        if i == 0 {
            let Some(x) = opt else {
                r_live = 1;
                continue;
            };
            o.b = x;
        }
        o.a = r_live;
    }
    let r_live: i32 = 99;
    o.r = r_live;
}

sys m2_iter9_b17_end_of_fn(o: &mut Out) {
    let opt: Option<i32> = None;
    let mut r17: i32 = 0;
    o.a = r17;
    for _i in 0..3 {
        let Some(x) = opt else {
            r17 = 1;
            continue;
        };
        o.b = x;
    }
}

schedule Update {
    m2_iter9_for_let_else_continue,
    m2_iter9_b17_end_of_fn,
}
"#;
    transpile_and_compile_rustc("m2_iter9_rustc_parity", iter9_src, "");
}

#[test]
fn rustc_compiles_m2_iter10_single_entity_fallback_queries_with_deny_warnings() {
    let iter10_src = r#"
module m2::iter10_single_entity;
use kalpa::prelude;

tag Hero;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Shield { hp: i32 = 10 }
resource Out {
    flag: bool = false,
    sum: f32 = 0.0,
    ent_count: i32 = 0,
}

sys m2_iter10_single_fallbacks(o: &mut Out) {
    // S2: single(e: Entity, p: &Pos).filter(...)
    if let Some((e, p)) = single(e: Entity, p: &Pos).filter(|(e, p)| p.x > 0.0) {
        o.sum = p.x + p.y;
        o.ent_count += 1;
        let _ = e;
    }

    // S3: single(e: Entity, p: &Pos).named("hero")
    if let Some((e, p)) = single(e: Entity, p: &Pos).named("hero") {
        o.sum += p.x;
        let _ = e;
    }

    // S5: single(e: Entity).with<Pos>().filter(...)
    if let Some(e) = single(e: Entity).with<Pos>().filter(|(e)| true) {
        o.ent_count += 1;
        let _ = e;
    }

    // S5b: single(e: Entity).with<Pos>().named("boss")
    if let Some(e) = single(e: Entity).with<Pos>().named("boss") {
        o.ent_count += 1;
        let _ = e;
    }

    // Discarded fallback single(...) statement
    single(e: Entity, p: &Pos).filter(|(e, p)| p.y > 0.0);

    // ParamSet fallback: single(e: Entity, p: &Pos, sh: ?&Shield).with<Hero>() alongside query(p: &mut Pos)
    if let Some((e, p, sh)) = single(e: Entity, p: &Pos, sh: ?&Shield).with<Hero>() {
        o.sum += p.x;
        if let Some(s) = sh {
            o.ent_count += s.hp;
        }
        let _ = e;
    }
    query(p: &mut Pos).with<Hero>().update(|(p)| {
        p.x += 1.0;
    });
}

schedule Update {
    m2_iter10_single_fallbacks,
}
"#;
    transpile_and_compile_rustc("m2_iter10_single_entity", iter10_src, "");
}

#[test]
fn rustc_compiles_m3_prefab_templates_overrides_children_and_sparse_with_deny_warnings() {
    let m3_src = r#"
module m3::rustc_parity;
use kalpa::prelude;

tag Spawner;
tag BossTag;
tag Homing;

state Match { @default Active, End }

fsm Ai for entity {
    @default Idle,
    Alert,
    transition Idle -> Alert when false;
}

component Stats { hp: f32 = 10.0, max_hp: f32 = 10.0, dmg: f32 = 1.0 }
@sparse component BigBuf { lanes: [f32; 20] = [0: 1.0, 19: 9.0, ..] }
@sparse component BigU8 { bytes: [u8; 32] = [0: 1_u8, ..] }

const translation: vec3 = vec3(1.0, 2.0, 3.0);

struct Loadout { power: f32 = 1.0, tier: u32 = 1_u32 }
enum Faction { @default Neutral = 0, Allied = 1 }
component UnitData { loadout: Loadout, faction: Faction = Faction::Neutral, leader: Entity }

prefab Red() {
    ShaderUniforms { params: [0: vec4(1.0, 0.0, 0.0, 1.0), 3: vec4::ONE, ..] },
    BigU8 { bytes: [0: 11_u8, 31: 99_u8, ..] },
}

prefab Bright() {
    ShaderUniforms { params: [1: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    BigU8 { bytes: [5: 42_u8, ..] },
}

prefab ConstShorthand() {
    EntityName("const_prefab"),
    Transform { translation },
}

prefab InnerTyped(loadout: Loadout, faction: Faction, leader: Entity) {
    UnitData { loadout, faction, leader },
}

prefab OuterTyped(loadout: Loadout, faction: Faction, leader: Entity) {
    ..InnerTyped(loadout, faction, leader),
    Transform { translation },
}

prefab BaseActor(hp: f32) {
    Stats { hp: hp, max_hp: hp, dmg: 12.0 },
    Transform {},
    SurfaceParams { unlit: 1_u8 },
    DespawnOnExit(Match::Active),
    Ai::Idle,
}

prefab BossActor(translation: vec3, dmg: f32, tint: vec4) {
    ..BaseActor(500.0),
    Transform { translation },
    Stats { dmg: dmg },
    ShaderUniforms { params: [0: tint, 3: vec4::ONE, ..] },
    BigBuf { lanes: [4: 4.5, 10: 10.5, ..] },
    BossTag,
    children [
        spawn {
            EntityName("boss_crown"),
            Transform { translation: vec3(0.0, 2.0, 0.0) },
        },
    ],
}

prefab UnusedSharedPrefab(p: vec3) {
    Transform { translation: p },
    Homing,
}

prefab BatchFx(hp: f32, tint: vec4) {
    ..BaseActor(hp),
    ShaderUniforms { params: [0: tint, 3: vec4::ONE, ..] },
    BigBuf { lanes: [4: 4.5, 10: 10.5, ..] },
}

sys setup {
    spawn {
        EntityName("sib_sparse"),
        ..Red(),
        ..Bright(),
    };
    spawn {
        ..ConstShorthand(),
    };
    spawn {
        EntityName("const_sys"),
        Transform { translation },
    };
    spawn {
        EntityName("boss"),
        ..BossActor(vec3(5.0, 1.0, 0.0), 75.0, vec4(1.0, 0.0, 0.0, 1.0)),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
        BigBuf { lanes: [10: 22.0, ..] },
        Homing,
        children [
            spawn {
                EntityName("boss_aura"),
                Transform { translation: vec3(1.0, 0.0, 0.0) },
            },
        ],
    };
    spawn { Spawner, Transform { translation: vec3(9.0, 0.0, 0.0) } };
    spawn_batch(0_u32..4_u32, |i| {
        ..BatchFx((i as f32) * 10.0 + 50.0, vec4(i as f32, 0.0, 0.0, 1.0)),
        ShaderUniforms { params: [1: vec4::Y, ..] },
        BigBuf { lanes: [4: 2.0, ..] },
        EntityName("batch_minion"),
    });
    spawn_batch(0_u32..2_u32, |_i| {
        ..Red(),
        ..Bright(),
        EntityName("sib_batch"),
    });
}

sys emit_from_spawner {
    query(e: Entity, tf: &Transform).with<Spawner>().spawn(|c| {
        ..BaseActor(c.tf.translation.x),
        ..OuterTyped(Loadout { power: 5.0, tier: 2_u32 }, Faction::Allied, c.e),
        Transform { translation: c.tf.translation },
        EntityName("emitted_minion"),
    });
}

schedule OnEnter(Match::Active) { setup }
schedule Update { emit_from_spawner }
schedule FixedUpdate { Ai }
"#;
    transpile_and_compile_rustc("m3_rustc_parity", m3_src, "");
}

#[test]
fn m4_when_and_immutable_transpile_compiles_with_rustc() {
    let m4_src = r#"
module m4::rustc_parity;
use kalpa::prelude;

state Match { @default Lobby, Playing, Victory, Defeat }
state Pause { @default Unpaused, Paused }
state Mode { @default Normal, Hard }

@immutable
component Stats {
    power: u32 = 10,
    crit: f32 = 0.25,
}

@immutable
@sparse
@no_pad
component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}

tag Upgrade;
tag Clear;

resource Out { sum: u32 = 0 }

sys setup {
    spawn { EntityName("hero"), Stats { power: 25_u32 }, Card { id: 7_u32, cost: 3_u32 }, Upgrade };
}

sys read_stats(out: &mut Out) {
    query(s: &Stats, c: &Card).for_each(|r| {
        out.sum += r.s.power + r.c.id;
    });
    if let Some(s) = single(s: &Stats) {
        out.sum += s.power;
    }
}

sys replace_or_strip {
    query(e: Entity, s: &Stats).with<Upgrade>().for_each(|r| {
        if r.s.power < 99_u32 {
            insert(r.e, { Stats { power: 99_u32 } });
        }
    });
    query(e: Entity).with<Clear>().for_each(|r| {
        remove<Stats>(r.e);
    });
}

sys on_end(out: &mut Out) {
    out.sum += 1_u32;
}

sys on_enter_gated(out: &mut Out) {
    out.sum += 10_u32;
}

sys on_exit_gated(out: &mut Out) {
    out.sum += 20_u32;
}

sys init_inherited(out: &mut Out) {
    out.sum += 100_u32;
}

schedule Startup { setup }
schedule Update when (in_state(Match::Playing) || in_state(Mode::Hard)) && !in_state(Pause::Paused) {
    read_stats,
    replace_or_strip when !(in_state(Match::Victory) && in_state(Match::Defeat)),
    once init_inherited,
}
schedule FixedUpdate when in_state(Match::Victory) || (!in_state(Pause::Paused) && in_state(Match::Defeat)) {
    on_end,
}
schedule OnEnter(Match::Playing) {
    on_enter_gated when in_state(Mode::Hard),
}
schedule OnExit(Match::Lobby) when in_state(Mode::Hard) || !in_state(Pause::Paused) {
    on_exit_gated,
}
"#;
    let mir = kratu::analyze(&kratu::parse(m4_src), &kratu::standard_host_schema())
        .expect("analyze m4_rustc_parity");
    let rust = kratu::transpile_rust(&mir).expect("transpile m4_rustc_parity");
    let compact: String = rust.split_whitespace().collect();
    assert!(
        compact.contains("OnEnter(Match::Playing),on_enter_gated.run_if(in_state(Mode::Hard))"),
        "expected OnEnter single run_if in transpiled Rust:\n{rust}"
    );
    assert!(
        compact.contains("OnExit(Match::Lobby),on_exit_gated.run_if(in_state(Mode::Hard).or_else(not(in_state(Pause::Paused))))"),
        "expected OnExit compound run_if in transpiled Rust:\n{rust}"
    );
    assert!(
        !compact.contains("init_inherited.after(KratuSet::DynUpdate).run_if("),
        "once inside `schedule ... when ...` must not emit `.run_if` in transpiled Rust:\n{rust}"
    );
    transpile_and_compile_rustc("m4_rustc_parity", m4_src, "");
}

#[test]
fn m5_self_contained_fsm_transpile_compiles_with_rustc() {
    let m5_src = r#"
module m5::rustc_parity;
use kalpa::prelude;

tag Marked;
@sparse component Shield { pts: f32 = 10.0 }
component UnitLog { seq: u32 = 0, ticks: u32 = 0, ready: bool = false, skip_exit: bool = false }
resource Stats { score: u32 = 0, total_ticks: u32 = 0 }
entity event Ping { amt: u32 }
message Notice { code: u32 }

fsm GuardFsm(stats: &mut Stats) for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, log: &mut UnitLog) {
    @default Patrol {
        on_enter || {
            stats.score += 1_u32;
        }
        tick |(tf, sh, log)| {
            if sh.is_some() {
                tf.translation.x += 1.0;
            }
            if log.ready {
                return;
            }
            log.ticks += 1_u32;
        }
        on_exit |(_, _, log)| {
            for i in 0..4 {
                if i == 1 && log.skip_exit {
                    return;
                }
                log.seq += 1_u32;
            }
            send(Notice { code: 3_u32 });
        }
    }
    Alert {
        on_enter |c| {
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { amt: 5_u32 });
        }
        tick |c| {
            c.log.ticks += 1_u32;
        }
        on_exit {
            stats.score += 10_u32;
        }
    },
    PlainIdle,
    Terminal {
        tick {
            stats.total_ticks += 1_u32;
        }
    },
    transition Patrol -> Alert
        when |(_, _, log)| log.ticks >= 3_u32
        do |(_, _, log)| {
            if log.skip_exit {
                return;
            }
            log.seq += 10_u32;
        };
    transition Alert -> Alert when |(_, _, log)| log.ticks < 5_u32;
    transition Alert -> Terminal when |(_, _, log)| log.ticks >= 5_u32;
}

sys setup {
    spawn { GuardFsm::Patrol, Transform {}, Shield {}, UnitLog {} };
}

sys read_msgs(stats: &mut Stats) {
    stats.score += messages<Notice>().reduce(0_u32, |acc, m| acc + m.code);
}

on Ping(ev, _t: Entity, stats: &mut Stats) {
    stats.score += ev.amt;
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { GuardFsm, read_msgs } }
"#;
    let mir = kratu::analyze(&kratu::parse(m5_src), &kratu::standard_host_schema())
        .expect("analyze m5_rustc_parity");
    let rust = kratu::transpile_rust(&mir).expect("transpile m5_rustc_parity");
    let compact: String = rust.split_whitespace().collect();
    assert!(
        compact.contains("GuardFsm::Patrol=>")
            && compact.contains("GuardFsm::Alert=>")
            && compact.contains("GuardFsm::Terminal=>"),
        "expected Patrol, Alert, and transition-less Terminal arms in transpiled Rust:\n{rust}"
    );
    assert!(
        !compact.contains("GuardFsm::PlainIdle=>"),
        "PlainIdle arm should fall into `_ => {{}}` cleanly:\n{rust}"
    );
    transpile_and_compile_rustc("m5_rustc_parity", m5_src, "");
}

#[test]
fn m5_iter2_exhaustive_divergence_and_if_expr_return_compiles_with_deny_warnings() {
    // Separate modules so `f` has NO other mutations in `p1a` / `p1b`, verifying zero `unused_mut`.
    let p1a_src = r#"
module m5::iter2_p1a;
component FsmData { cond: bool = true, hit: u32 = 0 }
fsm F for entity query(f: &mut FsmData) {
    @default A {
        tick |(f)| {
            if f.cond { return; } else { return; }
            f.hit += 1_u32;
        }
    },
}
schedule FixedUpdate { F }
"#;
    transpile_and_compile_rustc("m5_iter2_p1a", p1a_src, "");

    let p1b_src = r#"
module m5::iter2_p1b;
component FsmData { mode: u32 = 0, hit: u32 = 0 }
fsm F for entity query(f: &mut FsmData) {
    @default A {
        tick |(f)| {
            match f.mode {
                0_u32 => { return; }
                _ => { return; }
            }
            f.hit += 1_u32;
        }
    },
}
schedule FixedUpdate { F }
"#;
    transpile_and_compile_rustc("m5_iter2_p1b", p1b_src, "");

    let p1f_src = r#"
module m5::iter2_p1f;
component FsmData { cond: bool = true, v: u32 = 0 }
fsm F for entity query(f: &mut FsmData) {
    @default A {
        tick |(f)| {
            let x = if f.cond { return; 1_u32 } else { 2_u32 };
            f.v += x;
        }
    },
}
schedule FixedUpdate { F }
"#;
    transpile_and_compile_rustc("m5_iter2_p1f", p1f_src, "");

    let div_src = r#"
module m5::iter2_rustc_div;
use kalpa::prelude;

component FsmData { cond: bool = true, mode: u32 = 0, hit: u32 = 0, v: u32 = 0 }

fsm DivFsm for entity query(f: &mut FsmData) {
    @default P1a {
        tick |(f)| {
            if f.cond {
                return;
            } else {
                return;
            }
            f.hit += 1_u32;
        }
    },
    P1b {
        on_enter |(f)| {
            match f.mode {
                0_u32 => { return; }
                _ => { return; }
            }
            f.hit += 1_u32;
        }
        tick |(f)| {
            match f.cond {
                true => { return; }
                false => { return; }
                _ => {}
            }
            f.hit += 1_u32;
        }
    },
    P1f {
        tick |(f)| {
            let x = if f.cond { return; 1_u32 } else { 2_u32 };
            f.v += x;
        }
        on_exit |(f)| {
            let y = if f.cond { return; 1_u32 } else { return; 2_u32 };
            f.hit += y;
        }
    },
    transition P1a -> P1b when |(f)| f.mode == 1_u32;
    transition P1b -> P1f when |(f)| f.mode == 2_u32;
    transition P1f -> P1a when |(f)| f.mode == 3_u32;
}

sys setup {
    spawn { DivFsm::P1a, FsmData {} };
}

schedule Startup { setup }
schedule FixedUpdate { DivFsm }
"#;
    transpile_and_compile_rustc("m5_iter2_rustc_div", div_src, "");
}

#[test]
fn par_blocker_outer_local_mutation_compiles_with_rustc_and_preserves_inner_par() {
    let src = r#"
module m6::par_blocker_regression;
use kalpa::prelude;

struct Acc { sum: f32 = 0.0 }
component Pos { x: f32 = 1.0 }

sys outer_local_mutations {
    let mut total: f32 = 0.0;
    query(p: &mut Pos).update(|c| {
        total += c.p.x;
        c.p.x += 0.5;
    });

    let mut acc: Acc = Acc { sum: 0.0 };
    let mut bins: [i32; 4] = [0_i32; 4];
    query(p: &Pos).update(|c| {
        acc.sum += c.p.x;
        bins[0] += 1;
    });

    let mut flt_hits: i32 = 0_i32;
    let _ = query(p: &Pos).filter(|c| { flt_hits += 1; c.p.x > 0.0 }).count();

    let mut post_branch: i32 = 0_i32;
    query(p: &Pos).update(|c| {
        if c.p.x > 0.0 {
            let mut post_branch: i32 = 1;
            post_branch += 1;
        }
        post_branch += 1;
    });
}

@par
sys inner_local_mutations {
    let dt: f32 = 0.5;
    query(p: &mut Pos).update(|c| {
        let mut tmp: f32 = 0.0;
        tmp += dt;
        let (pa, pb) = (1.0_f32, 2.0_f32);
        let mut a: f32 = pa;
        let mut b: f32 = pb;
        let mut arr: [f32; 2] = [0.0; 2];
        arr[0] = tmp;
        a += arr[0];
        b -= 0.25;
        for i in 0..2 {
            a += i as f32;
        }
        c.p.x += a + b;
    });
}

schedule Update {
    outer_local_mutations,
    inner_local_mutations,
}
"#;

    let mir = kratu::analyze(&kratu::parse(src), &kratu::standard_host_schema())
        .expect("analyze par_blocker_regression");
    let outer_sys = mir
        .systems
        .iter()
        .find(|s| s.name == "outer_local_mutations")
        .expect("outer_local_mutations");
    assert!(
        outer_sys.queries.iter().all(|q| !q.parallel) && !outer_sys.is_par,
        "all outer-local-mutating queries must disable FOR_EACH_PAR"
    );
    let inner_sys = mir
        .systems
        .iter()
        .find(|s| s.name == "inner_local_mutations")
        .expect("inner_local_mutations");
    assert!(
        inner_sys.queries[0].parallel && inner_sys.is_par,
        "closure-local mutations with read-only outer capture must stay parallel"
    );

    let rust = kratu::transpile_rust(&mir).expect("transpile par_blocker_regression");
    assert!(
        rust.contains(".par_iter_mut().for_each("),
        "inner_local_mutations must still emit par_iter_mut().for_each:\n{rust}"
    );
    assert_eq!(
        rust.matches(".par_iter").count(),
        1,
        "outer_local_mutations queries must emit sequential `for ... in` loops (only inner_local_mutations uses par_iter):\n{rust}"
    );

    transpile_and_compile_rustc("par_blocker_outer_local_regression", src, "");
}

#[test]
fn rustc_compiles_tier5_let_some_else_fsm_compound_diverge_and_for_block_end() {
    let src = r#"
module test::tier5_regressions;
use kalpa::prelude;

component C { x: u32 = 1 }
component OptMut { acc: u32 = 0 }
component Cfg { flag: bool = true, mode: u32 = 0, out: f32 = 0.0 }
resource Out { observed: u32 = 0, sum: i32 = 0 }

fsm Tier5Fsm for entity query(om: Option<&mut OptMut>, cfg: &mut Cfg) {
    @default A {
        tick |(om, cfg)| {
            // BUG-2 inside FSM hook
            let Some(m) = om else {
                return;
            };
            m.acc += 5_u32;
            // BUG-3 [1a]: binary + diverging if
            let _x = 1_u32 + if cfg.flag { return; 1_u32 } else { return; 2_u32 };
        }
    },
    B {
        on_enter |(_, cfg)| {
            // BUG-3 [1b]: tuple containing diverging if
            let (_a, _b) = (if cfg.flag { return; 1_u32 } else { return; 2_u32 }, 3_u32);
        }
        tick |(_, cfg)| {
            // BUG-3 [1c]: assignment of binary + diverging if
            cfg.out = 1.0 + if cfg.flag { return; 1.0 } else { return; 2.0 };
        }
        on_exit |(_, cfg)| {
            // BUG-3 match variant + short-circuit &&/|| + nested diverging if
            let _sc = cfg.flag && if cfg.mode == 0_u32 { return; true } else { return; false };
            let _nested = if cfg.flag {
                1_u32 + if cfg.mode == 0_u32 { return; 1_u32 } else { return; 2_u32 }
            } else {
                5_u32
            };
            let _m = 10_u32 + match cfg.mode {
                0_u32 => { return; 1_u32 }
                _ => { return; 2_u32 }
            };
        }
    },
    transition A -> B when |(_, cfg)| cfg.mode == 1_u32;
}

sys init {
    spawn { C { x: 10_u32 } };
    spawn { Tier5Fsm::A, OptMut { acc: 0_u32 }, Cfg {} };
}

sys step(out: &mut Out) {
    // BUG-2 inside query update
    query(c: Option<&mut C>).with<C>().update(|(opt_c,)| {
        let Some(c) = opt_c else {
            return;
        };
        c.x += 5_u32;
    });
    if let Some(c) = single(c: &C) {
        out.observed = c.x;
    }

    // BUG-4: ForRange `end` bound with bare block expression (`0..({ ... })` and `0..=({ ... })`)
    let mut acc: i32 = 0;
    for i in 0..({ let n = 3; n }) {
        acc += i;
    }
    for j in 0..=({ let m = 2; m }) {
        acc += j;
    }
    out.sum = acc;
}

schedule Startup { init }
schedule Update { Tier5Fsm, step }
"#;
    transpile_and_compile_rustc("tier5_regressions", src, "");
}

#[test]
fn rustc_compiles_tier5_synthetic_block_diverging_tails_in_fsm_hooks() {
    let src = r#"
module test::tier5_synth_blk_div;
use kalpa::prelude;

component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }

fn combine(a: u32, b: u32) -> u32 {
    a + b
}

fsm SynthBlkFsm for entity query(cfg: &mut Cfg) {
    @default C1 {
        tick |(cfg,)| {
            // [c1] Block with diverging `if` tail in binary expression
            let _x: u32 = 1_u32 + {
                cfg.log += 10_u32;
                if cfg.flag { return; 3_u32 } else { return; 4_u32 }
            };
        }
    },
    C2 {
        on_enter |(cfg,)| {
            // [c2] Block with direct `return;` in binary expression
            let _x: u32 = 1_u32 + { cfg.log += 10_u32; return; 3_u32 };
        }
        tick |(cfg,)| {
            // [c3] Diverging block in `if` condition
            if ({ cfg.log += 1_u32; if cfg.flag { return; true } else { return; false } }) {
                cfg.log += 99_u32;
            }
        }
        on_exit |(cfg,)| {
            // [c4] Diverging block in `match` scrutinee
            match ({ cfg.log += 1_u32; if cfg.flag { return; 0_u32 } else { return; 1_u32 } }) {
                0_u32 => { cfg.log += 10_u32; }
                _ => {}
            }
        }
    },
    C1e {
        on_enter |(cfg,)| {
            // [c1e] `if` whose branches are both diverging blocks inside binary expression
            let _x: u32 = 1_u32 + (if cfg.flag { { cfg.log += 10_u32; return; 3_u32 } } else { { cfg.log += 20_u32; return; 4_u32 } });
        }
        tick |(cfg,)| {
            // Nested block inside binary expression
            let _x: u32 = 1_u32 + {
                let _a = 1_u32;
                {
                    cfg.log += 10_u32;
                    if cfg.flag { return; 3_u32 } else { return; 4_u32 }
                }
            };
        }
        on_exit |(cfg,)| {
            // Assign RHS + ForRange bounds + HelperFnCall args + standalone block stmt in `if`
            if cfg.mode == 0_u32 {
                cfg.log = 1_u32 + { cfg.log += 10_u32; return; 3_u32 };
            } else if cfg.mode == 1_u32 {
                for _i in ({ cfg.log += 1_u32; return; 0_u32 })..3_u32 {
                    cfg.log += 50_u32;
                }
            } else if cfg.mode == 2_u32 {
                for _i in 0_u32..({ cfg.log += 2_u32; return; 3_u32 }) {
                    cfg.log += 50_u32;
                }
            } else if cfg.mode == 3_u32 {
                let _c = combine(1_u32, { cfg.log += 3_u32; return; 4_u32 });
            } else if cfg.mode == 4_u32 {
                let _m = 1_u32 + match cfg.flag {
                    true => { { cfg.log += 5_u32; return; 1_u32 } }
                    false => { { cfg.log += 6_u32; return; 2_u32 } }
                };
            } else {
                {
                    cfg.log += 4_u32;
                    return;
                };
                cfg.log += 99_u32;
            }
        }
    },
    transition C1 -> C2 when |(cfg,)| cfg.mode == 1_u32;
    transition C2 -> C1e when |(cfg,)| cfg.mode == 2_u32;
    transition C1e -> C1 when |(cfg,)| cfg.mode == 3_u32;
}

sys setup {
    spawn { SynthBlkFsm::C1, Cfg {} };
}

schedule Startup { setup }
schedule Update { SynthBlkFsm }
"#;
    transpile_and_compile_rustc("tier5_synth_blk_div", src, "");
}

#[test]
fn rustc_compiles_tier5_gap2_gap3_gap4_fn_sys_update_obs_fsm_when_and_for_break() {
    let src = r#"
module test::tier5_gaps_rustc;
use kalpa::prelude;

component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
component Extra { val: u32 = 1 }
event Ping { v: u32 = 1 }

fn helper_div(flag: bool) -> u32 {
    let x: u32 = 1_u32 + {
        if flag { return 10_u32; 2_u32 } else { return 20_u32; 3_u32 }
    };
    x
}

fn helper_ret_div(flag: bool) -> u32 {
    return 1_u32 + {
        if flag { return 30_u32; 2_u32 } else { return 40_u32; 3_u32 }
    };
}

fsm LoopDivFsm for entity query(cfg: &mut Cfg) {
    @default A {
        tick |(cfg,)| {
            for _i in 0_u32..3_u32 {
                if cfg.flag {
                    let _x: u32 = 1_u32 + { cfg.log += 1_u32; break; 2_u32 };
                } else {
                    let _y: u32 = 1_u32 + { cfg.log += 2_u32; continue; 3_u32 };
                }
            }
        }
    },
    B {
        on_enter |(cfg,)| {
            spawn_batch(0_u32..2_u32, |idx| {
                Cfg {
                    flag: true,
                    mode: idx,
                    log: {
                        for _j in 0_u32..2_u32 {
                            let _k: u32 = 1_u32 + { break; 2_u32 };
                        }
                        idx
                    },
                }
            });
        }
        tick |c| {
            let _n: usize = query(ex: &Extra).entity(c.entity).filter(|(ex,)| {
                for _i in 0_u32..2_u32 {
                    let _x: u32 = 1_u32 + { break; 2_u32 };
                }
                ex.val > 0_u32
            }).count();
        }
    },
    transition A -> B when |(cfg,)| {
        for _i in 0_u32..2_u32 {
            let _x: u32 = 1_u32 + { break; 2_u32 };
        }
        cfg.mode == 1_u32
    };
}

sys s_ret {
    let _h1: u32 = helper_div(true);
    let _h2: u32 = helper_ret_div(false);
    let _a: u32 = 1_u32 + { return; 2_u32 };
    let _dead: usize = query(cfg: &Cfg).count();
}

sys s_update_for {
    query(cfg: &mut Cfg).update(|(cfg,)| {
        let _b: u32 = 1_u32 + { cfg.log += 1_u32; return; 2_u32 };
    });
    for _i in 0_u32..3_u32 {
        let _x: u32 = 1_u32 + { break; 2_u32 };
    }
    for j in 0_u32..2_u32 {
        spawn { Cfg { flag: true, mode: j, log: if j == 9_u32 { return; 0_u32 } else { 5_u32 } } };
    }
}

on Ping(ev) {
    let _x: u32 = ev.v + { return; 1_u32 };
}

sys setup {
    spawn { LoopDivFsm::A, Cfg {} };
    spawn { Extra {} };
}

schedule Startup { setup }
schedule Update { LoopDivFsm, s_ret, s_update_for }
"#;
    transpile_and_compile_rustc("tier5_gaps_rustc", src, "");
}
