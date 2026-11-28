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
