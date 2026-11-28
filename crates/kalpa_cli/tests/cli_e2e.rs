#![forbid(unsafe_code)]
//! End-to-end CLI tests for the `kalpa` binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let dir = base.join(format!("kalpa_cli_e2e_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn kalpa_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kalpa")
}

#[test]
fn help_and_version_succeed() {
    for args in [
        vec!["--help"],
        vec!["--version"],
        vec!["new", "--help"],
        vec!["init", "--help"],
        vec!["run", "--help"],
        vec!["fmt", "--help"],
        vec!["lint", "--help"],
        vec!["transpile", "--help"],
        vec!["doctor", "--help"],
    ] {
        let out = Command::new(kalpa_bin())
            .args(&args)
            .output()
            .expect("spawn kalpa");
        assert!(
            out.status.success(),
            "`kalpa {:?}` failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn new_and_workflow_commands_work_for_all_templates() {
    let tmp = TempDir::new("templates");
    for (tpl, has_shader) in [("3d", false), ("hud", true), ("headless", false)] {
        let proj_name = format!("demo-{tpl}");
        let proj_dir = tmp.path().join(&proj_name);

        let create_out = Command::new(kalpa_bin())
            .args([
                "new",
                &proj_name,
                proj_dir.to_str().expect("utf8 path"),
                "--template",
                tpl,
                "--no-git",
            ])
            .output()
            .expect("spawn kalpa new");
        assert!(
            create_out.status.success(),
            "kalpa new ({tpl}) failed: {}",
            String::from_utf8_lossy(&create_out.stderr)
        );

        assert!(proj_dir.join("Cargo.toml").is_file());
        assert!(proj_dir.join("src/main.rs").is_file());
        assert!(proj_dir.join("assets/scripts/main.kratu").is_file());
        assert_eq!(
            proj_dir.join("assets/shaders/hologram.wesl").is_file(),
            has_shader
        );

        let fmt_out = Command::new(kalpa_bin())
            .args(["fmt", "--check"])
            .current_dir(&proj_dir)
            .output()
            .expect("spawn kalpa fmt");
        assert!(
            fmt_out.status.success(),
            "kalpa fmt --check ({tpl}) failed: {}",
            String::from_utf8_lossy(&fmt_out.stderr)
        );

        let lint_out = Command::new(kalpa_bin())
            .args(["lint", "--deny-warnings"])
            .current_dir(&proj_dir)
            .output()
            .expect("spawn kalpa lint");
        assert!(
            lint_out.status.success(),
            "kalpa lint --deny-warnings ({tpl}) failed: {}",
            String::from_utf8_lossy(&lint_out.stderr)
        );

        let transpile_out = Command::new(kalpa_bin())
            .args(["transpile", "--check", "--deny-warnings"])
            .current_dir(&proj_dir)
            .output()
            .expect("spawn kalpa transpile");
        assert!(
            transpile_out.status.success(),
            "kalpa transpile --check ({tpl}) failed: {}",
            String::from_utf8_lossy(&transpile_out.stderr)
        );

        let doctor_out = Command::new(kalpa_bin())
            .args(["doctor"])
            .current_dir(&proj_dir)
            .output()
            .expect("spawn kalpa doctor");
        assert!(
            doctor_out.status.success(),
            "kalpa doctor ({tpl}) failed: {}",
            String::from_utf8_lossy(&doctor_out.stderr)
        );
    }
}

#[test]
fn overwrite_protection_and_init_in_existing_dir() {
    let tmp = TempDir::new("init_and_force");
    let dir = tmp.path().join("my-existing-app");
    fs::create_dir_all(&dir).expect("create target dir");

    let init_out = Command::new(kalpa_bin())
        .args(["init", "--no-git"])
        .current_dir(&dir)
        .output()
        .expect("spawn kalpa init");
    assert!(
        init_out.status.success(),
        "kalpa init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    let cargo_toml = fs::read_to_string(dir.join("Cargo.toml")).expect("read Cargo.toml");
    assert!(cargo_toml.contains("name = \"my-existing-app\""));

    // Second `init` without `--force` must refuse to overwrite.
    let second_init = Command::new(kalpa_bin())
        .args(["init", "--no-git"])
        .current_dir(&dir)
        .output()
        .expect("spawn second kalpa init");
    assert!(!second_init.status.success());

    // With `--force`, it succeeds.
    let forced_init = Command::new(kalpa_bin())
        .args(["init", "--no-git", "--force"])
        .current_dir(&dir)
        .output()
        .expect("spawn forced kalpa init");
    assert!(
        forced_init.status.success(),
        "kalpa init --force failed: {}",
        String::from_utf8_lossy(&forced_init.stderr)
    );
}

#[test]
fn cli_help_subcommands_empty_args_and_error_codes() {
    let empty_out = Command::new(kalpa_bin())
        .output()
        .expect("spawn kalpa with no args");
    assert!(empty_out.status.success());
    assert!(String::from_utf8_lossy(&empty_out.stdout).contains("USAGE:"));

    for sub in ["new", "init", "run", "fmt", "lint", "transpile", "doctor"] {
        let out = Command::new(kalpa_bin())
            .args(["help", sub])
            .output()
            .expect("spawn kalpa help");
        assert!(out.status.success(), "kalpa help {sub} failed");
    }

    let bad_help = Command::new(kalpa_bin())
        .args(["help", "new", "extra"])
        .output()
        .expect("spawn kalpa help extra");
    assert_eq!(bad_help.status.code(), Some(2));

    let bad_sub = Command::new(kalpa_bin())
        .args(["no-such-cmd"])
        .output()
        .expect("spawn kalpa unknown");
    assert_eq!(bad_sub.status.code(), Some(2));
}

#[test]
fn new_supports_kalpa_root_env_kalpa_git_and_flag_equals_syntax() {
    let tmp = TempDir::new("kalpa_root_and_git");

    // 1. Fake KALPA_ROOT workspace detection override
    let fake_ws = tmp.path().join("fake_kalpa_ws");
    for crate_name in ["kalpa_abi", "kalpa_sync", "kalpa_runtime", "kratu"] {
        let dir = fake_ws.join("crates").join(crate_name);
        fs::create_dir_all(&dir).expect("mkdir fake crate");
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"stub\"\n")
            .expect("write Cargo.toml");
    }

    let env_proj = tmp.path().join("env-proj");
    let env_out = Command::new(kalpa_bin())
        .env("KALPA_ROOT", &fake_ws)
        .args([
            "new",
            "env-proj",
            env_proj.to_str().expect("utf8"),
            "--template=hud",
            "--no-git",
        ])
        .output()
        .expect("spawn kalpa new with KALPA_ROOT");
    assert!(
        env_out.status.success(),
        "kalpa new with KALPA_ROOT failed: {}",
        String::from_utf8_lossy(&env_out.stderr)
    );
    let env_cargo = fs::read_to_string(env_proj.join("Cargo.toml")).expect("read Cargo.toml");
    let canon_ws = fs::canonicalize(&fake_ws).unwrap_or(fake_ws);
    assert!(
        env_cargo.contains(&canon_ws.to_string_lossy().replace('\\', "/")),
        "expected Cargo.toml to reference KALPA_ROOT {}: {env_cargo}",
        canon_ws.display()
    );
    assert!(env_proj.join("assets/shaders/hologram.wesl").is_file());

    // 2. `--kalpa-git` with `--branch`, `--rev`, `--tag` and conflicting flag rejection
    for (idx, selector) in [
        vec!["--branch=main"],
        vec!["--rev", "0123456789abcdef"],
        vec!["--tag=v0.1.0"],
        vec![],
    ]
    .into_iter()
    .enumerate()
    {
        let dir = tmp.path().join(format!("git-proj-{idx}"));
        let mut args = vec![
            "new".to_string(),
            format!("git-proj-{idx}"),
            dir.to_string_lossy().into_owned(),
            "--template=headless".to_string(),
            "--kalpa-git=https://example.com/kalpa.git".to_string(),
            "--no-git".to_string(),
        ];
        args.extend(selector.iter().map(|s| (*s).to_string()));

        let out = Command::new(kalpa_bin())
            .args(&args)
            .output()
            .expect("spawn kalpa new --kalpa-git");
        assert!(
            out.status.success(),
            "kalpa new --kalpa-git ({idx}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let cargo = fs::read_to_string(dir.join("Cargo.toml")).expect("read Cargo.toml");
        assert!(cargo.contains("git = \"https://example.com/kalpa.git\""));
        assert!(!cargo.contains("kalpa_sync ="));
    }

    // Conflicting `--branch` + `--tag` returns exit 2
    let conflict = Command::new(kalpa_bin())
        .args([
            "new",
            "bad-proj",
            "--kalpa-git",
            "https://example.com/kalpa.git",
            "--branch",
            "main",
            "--tag",
            "v1.0",
        ])
        .current_dir(tmp.path())
        .output()
        .expect("spawn conflicting flags");
    assert_eq!(conflict.status.code(), Some(2));
}

#[test]
fn fmt_lint_and_transpile_e2e_stdin_warnings_and_outputs() {
    use std::io::Write as _;
    use std::process::Stdio;

    let tmp = TempDir::new("workflow_e2e");

    // Stdin formatting (`kalpa fmt --stdout -`)
    let mut fmt_child = Command::new(kalpa_bin())
        .args(["fmt", "--stdout", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kalpa fmt stdin");
    fmt_child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(b"module   demo::stdin ;\n\ntag  Hero ;\n")
        .expect("write stdin");
    let fmt_res = fmt_child.wait_with_output().expect("wait fmt");
    assert!(fmt_res.status.success());
    let formatted_stdin = String::from_utf8_lossy(&fmt_res.stdout);
    assert_eq!(formatted_stdin, "module demo::stdin;\n\ntag Hero;\n");

    // In-place formatting + `--diff` + `--check` inside project `assets/scripts`
    let proj = tmp.path().join("fmt-proj");
    let new_res = Command::new(kalpa_bin())
        .args(["new", "fmt-proj", proj.to_str().expect("utf8"), "--no-git"])
        .output()
        .expect("spawn kalpa new");
    assert!(new_res.status.success());

    let extra_dir = proj.join("assets/scripts/nested");
    fs::create_dir_all(&extra_dir).expect("mkdir nested");
    let dirty_file = extra_dir.join("dirty.kratu");
    fs::write(&dirty_file, "module   fmt_proj::dirty ;\n\ntag  Alpha ;\n").expect("write dirty");

    let diff_out = Command::new(kalpa_bin())
        .args(["fmt", "--diff"])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa fmt --diff");
    assert_eq!(diff_out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&diff_out.stdout).contains("+++ "));

    let check_fail = Command::new(kalpa_bin())
        .args(["fmt", "--check"])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa fmt --check fail");
    assert_eq!(check_fail.status.code(), Some(1));

    let fix_out = Command::new(kalpa_bin())
        .args(["fmt"])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa fmt");
    assert!(fix_out.status.success());

    let check_ok = Command::new(kalpa_bin())
        .args(["fmt", "--check"])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa fmt --check ok");
    assert!(check_ok.status.success());

    // Lint warning vs `--deny-warnings` vs `--allow`
    let warn_file = tmp.path().join("warn.kratu");
    fs::write(
        &warn_file,
        "module warn::demo;\n\ncomponent Unused { x: f32 = 0.0, }\n\nsys empty_sys {}\n\nschedule Startup {\n    empty_sys,\n}\n",
    )
    .expect("write warn.kratu");

    let lint_warn = Command::new(kalpa_bin())
        .args(["lint", warn_file.to_str().expect("utf8")])
        .output()
        .expect("spawn kalpa lint warn");
    assert!(lint_warn.status.success());
    assert!(String::from_utf8_lossy(&lint_warn.stderr).contains("warning"));

    let lint_deny = Command::new(kalpa_bin())
        .args(["lint", "--deny-warnings", warn_file.to_str().expect("utf8")])
        .output()
        .expect("spawn kalpa lint --deny-warnings");
    assert_eq!(lint_deny.status.code(), Some(1));

    let list_lints = Command::new(kalpa_bin())
        .args(["lint", "--list-lints"])
        .output()
        .expect("spawn kalpa lint --list-lints");
    assert!(list_lints.status.success());
    assert!(String::from_utf8_lossy(&list_lints.stdout).contains("W0201"));

    // Transpile `--out-dir`, `--no-fmt`, `--deny-warnings`, and stdin `-`
    let out_dir = tmp.path().join("gen_rs");
    let tr_dir = Command::new(kalpa_bin())
        .args(["transpile", "--out-dir", out_dir.to_str().expect("utf8")])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa transpile --out-dir");
    assert!(
        tr_dir.status.success(),
        "kalpa transpile --out-dir failed: {}",
        String::from_utf8_lossy(&tr_dir.stderr)
    );
    let main_rs = fs::read_to_string(out_dir.join("main.rs")).expect("read generated main.rs");
    assert!(main_rs.contains("#![forbid(unsafe_code)]"));
    assert!(main_rs.contains("impl Plugin for"));
    assert!(main_rs.contains("pub fn setup_scene"));
    let dirty_rs = fs::read_to_string(out_dir.join("dirty.rs")).expect("read generated dirty.rs");
    assert!(dirty_rs.contains("pub struct Alpha;"));

    let tr_deny = Command::new(kalpa_bin())
        .args([
            "transpile",
            "--check",
            "--deny-warnings",
            warn_file.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn kalpa transpile --deny-warnings");
    assert_eq!(tr_deny.status.code(), Some(1));

    let mut tr_stdin = Command::new(kalpa_bin())
        .args(["transpile", "--no-fmt", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kalpa transpile stdin");
    tr_stdin
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(b"module stdin::tr;\n\ntag Ping;\n\nsys s { spawn { Ping }; }\n\nschedule Startup { s, }\n")
        .expect("write stdin");
    let tr_stdin_res = tr_stdin.wait_with_output().expect("wait transpile stdin");
    assert!(tr_stdin_res.status.success());
    assert!(String::from_utf8_lossy(&tr_stdin_res.stdout).contains("#![forbid(unsafe_code)]"));
}

#[test]
fn run_and_doctor_e2e_cover_project_states_errors_and_cargo_invocation() {
    let tmp = TempDir::new("run_and_doctor");

    // 1. `kalpa run` outside a project (no Cargo.toml) returns exit 1
    let empty_dir = tmp.path().join("outside");
    fs::create_dir_all(&empty_dir).expect("mkdir outside");
    let run_missing = Command::new(kalpa_bin())
        .args(["run"])
        .current_dir(&empty_dir)
        .output()
        .expect("spawn kalpa run outside");
    assert_eq!(run_missing.status.code(), Some(1));

    // 2. `kalpa run` with fake `cargo` on PATH verifies exact flags without building Bevy
    let fake_bin = tmp.path().join("bin");
    fs::create_dir_all(&fake_bin).expect("mkdir fake bin");
    let args_log = tmp.path().join("cargo_args.txt");
    let fake_cargo = fake_bin.join("cargo");
    fs::write(
        &fake_cargo,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nexit 0\n",
            args_log.display()
        ),
    )
    .expect("write fake cargo");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut perms = fs::metadata(&fake_cargo).expect("stat").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_cargo, perms).expect("chmod");
    }

    let proj = tmp.path().join("run-proj");
    fs::create_dir_all(&proj).expect("mkdir run-proj");
    fs::write(proj.join("Cargo.toml"), "[package]\nname = \"run-proj\"\n").expect("write manifest");

    let run_ok = Command::new(kalpa_bin())
        .env("PATH", &fake_bin)
        .args(["run", "--dylib", "--release", "--", "--windowed"])
        .current_dir(&proj)
        .output()
        .expect("spawn kalpa run with fake cargo");
    assert!(run_ok.status.success());
    let recorded = fs::read_to_string(&args_log).expect("read cargo args");
    let lines: Vec<&str> = recorded.lines().collect();
    assert_eq!(
        lines,
        vec![
            "run",
            "--release",
            "--features",
            "kratu-jit,dev-dylib",
            "--",
            "--windowed",
        ]
    );

    // `--no-jit` omits kratu-jit feature
    let run_no_jit = Command::new(kalpa_bin())
        .env("PATH", &fake_bin)
        .args([
            "run",
            "--no-jit",
            "--manifest-path",
            proj.join("Cargo.toml").to_str().expect("utf8"),
        ])
        .current_dir(&empty_dir)
        .output()
        .expect("spawn kalpa run --no-jit");
    assert!(run_no_jit.status.success());
    let recorded_no_jit = fs::read_to_string(&args_log).expect("read cargo args");
    assert!(!recorded_no_jit.contains("kratu-jit"));

    // 3. `kalpa doctor` outside project succeeds
    let doc_outside = Command::new(kalpa_bin())
        .args(["doctor"])
        .current_dir(&empty_dir)
        .output()
        .expect("spawn kalpa doctor outside");
    assert!(doc_outside.status.success());
    assert!(String::from_utf8_lossy(&doc_outside.stdout).contains("Summary:"));

    // `kalpa doctor --strict` with empty PATH fails with exit 1
    let doc_strict_fail = Command::new(kalpa_bin())
        .env("PATH", &empty_dir)
        .args(["doctor", "--strict"])
        .current_dir(&empty_dir)
        .output()
        .expect("spawn kalpa doctor --strict");
    assert_eq!(doc_strict_fail.status.code(), Some(1));

    // `kalpa doctor` with unknown option fails with exit 2
    let doc_bad_opt = Command::new(kalpa_bin())
        .args(["doctor", "--bogus"])
        .output()
        .expect("spawn kalpa doctor --bogus");
    assert_eq!(doc_bad_opt.status.code(), Some(2));

    // `kalpa doctor` inside valid project with broken .kratu script fails with exit 1
    let doc_proj = tmp.path().join("doc-proj");
    let create_doc_proj = Command::new(kalpa_bin())
        .args([
            "new",
            "doc-proj",
            doc_proj.to_str().expect("utf8"),
            "--no-git",
        ])
        .output()
        .expect("create doc-proj");
    assert!(create_doc_proj.status.success());

    let doc_clean = Command::new(kalpa_bin())
        .args(["doctor"])
        .current_dir(&doc_proj)
        .output()
        .expect("doctor clean");
    assert!(doc_clean.status.success());
    assert!(String::from_utf8_lossy(&doc_clean.stdout).contains("analyzed cleanly"));

    fs::write(
        doc_proj.join("assets/scripts/broken.kratu"),
        "module broken;\nsys {\n",
    )
    .expect("write broken script");
    let doc_broken = Command::new(kalpa_bin())
        .args(["doctor"])
        .current_dir(&doc_proj)
        .output()
        .expect("doctor broken");
    assert_eq!(doc_broken.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&doc_broken.stdout).contains("failed parse/sema analysis"));
}
