//! Integration tests for the standalone `kratu-lint` CLI binary and `W0201`–`W0210` lint rules.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Path to the compiled `kratu-lint` binary provided by Cargo.
const BIN: &str = env!("CARGO_BIN_EXE_kratu-lint");

/// Counter for unique temporary test directories.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns the workspace root directory (`crates/kratu/../..`).
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("kratu crate lives under <workspace>/crates/kratu")
        .to_path_buf()
}

/// Creates a unique temporary directory under `std::env::temp_dir()`.
fn make_temp_dir(label: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kratu_cli_lint_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Runs `kratu-lint` on stdin with the given extra arguments.
fn run_stdin(args: &[&str], source: &str) -> Output {
    let mut child = Command::new(BIN)
        .args(args)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kratu-lint");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(source.as_bytes())
            .expect("write stdin source");
    }
    child.wait_with_output().expect("wait kratu-lint")
}

#[test]
fn help_version_and_list_lints_exit_zero() {
    let help = Command::new(BIN)
        .arg("--help")
        .output()
        .expect("run --help");
    assert_eq!(help.status.code(), Some(0));
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("USAGE:"));
    assert!(help_out.contains("--deny-warnings"));
    assert!(help_out.contains("--list-lints"));
    assert!(help_out.contains("--allow"));

    let short_help = Command::new(BIN).arg("-h").output().expect("run -h");
    assert_eq!(short_help.status.code(), Some(0));
    assert_eq!(help.stdout, short_help.stdout);

    let version = Command::new(BIN)
        .arg("--version")
        .output()
        .expect("run --version");
    assert_eq!(version.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&version.stdout).trim(),
        format!("kratu-lint {}", env!("CARGO_PKG_VERSION"))
    );

    let short_ver = Command::new(BIN).arg("-V").output().expect("run -V");
    assert_eq!(short_ver.status.code(), Some(0));
    assert_eq!(version.stdout, short_ver.stdout);

    let list = Command::new(BIN)
        .arg("--list-lints")
        .output()
        .expect("run --list-lints");
    assert_eq!(list.status.code(), Some(0));
    let list_out = String::from_utf8_lossy(&list.stdout);
    for code in [
        "W0101", "W0102", "W0103", "W0104", "W0201", "W0202", "W0203", "W0204", "W0205", "W0206",
        "W0207", "W0208", "W0209", "W0210",
    ] {
        assert!(list_out.contains(code), "missing {code} in --list-lints");
    }
    assert!(list_out.contains("naming_convention"));
    assert!(list_out.contains("dead_code_after_return"));
}

#[test]
fn lints_ecs_and_arena_fixtures() {
    let root = workspace_root();
    let ecs = root.join("examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
    let arena = root.join("examples/sandbox/tests/fixtures/arena.kratu");

    let ecs_out = Command::new(BIN)
        .arg(&ecs)
        .output()
        .expect("lint 01_ecs_queries.kratu");
    assert_eq!(
        ecs_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&ecs_out.stderr)
    );

    let arena_out = Command::new(BIN)
        .arg(&arena)
        .output()
        .expect("lint arena.kratu");
    assert_eq!(
        arena_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&arena_out.stderr)
    );
}

#[test]
fn cli_usage_errors_exit_two_and_missing_file_exits_one() {
    let no_args = Command::new(BIN).output().expect("run no args");
    assert_eq!(no_args.status.code(), Some(2));

    let unknown_opt = Command::new(BIN)
        .arg("--bogus-flag")
        .output()
        .expect("run unknown opt");
    assert_eq!(unknown_opt.status.code(), Some(2));

    let unknown_lint = Command::new(BIN)
        .args(["--allow", "W9999", "-"])
        .output()
        .expect("run unknown lint");
    assert_eq!(unknown_lint.status.code(), Some(2));

    let missing_file = Command::new(BIN)
        .arg("/nonexistent/path/does_not_exist.kratu")
        .output()
        .expect("run missing file");
    assert_eq!(missing_file.status.code(), Some(1));
}

#[test]
fn directory_scan_and_quiet_and_deny_flags() {
    let dir = make_temp_dir("dir_scan");
    let sub = dir.join("nested");
    fs::create_dir_all(&sub).expect("create nested");

    let clean_src = "\
module demo::a;
component Vel { v: f32 = 1.0 }
sys tick { query(v: &Vel).count(); }
schedule Update { tick }
";
    let warn_src = "\
module demo::b;
sys empty_sys {}
schedule Update { empty_sys }
";
    fs::write(dir.join("a.kratu"), clean_src).expect("write a.kratu");
    fs::write(sub.join("b.kratu"), warn_src).expect("write b.kratu");

    // Default: warnings printed to stderr, exit 0.
    let out = Command::new(BIN)
        .args(["--no-std-schema", dir.to_str().unwrap()])
        .output()
        .expect("lint dir");
    assert_eq!(out.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning[W0202]"), "stderr: {stderr}");

    // `-q` suppresses warnings, exit 0.
    let quiet_out = Command::new(BIN)
        .args(["--no-std-schema", "-q", dir.to_str().unwrap()])
        .output()
        .expect("lint dir quiet");
    assert_eq!(quiet_out.status.code(), Some(0));
    assert!(quiet_out.stderr.is_empty());

    // `--deny-warnings` promotes warning to error, exit 1.
    let deny_all = Command::new(BIN)
        .args(["--no-std-schema", "--deny-warnings", dir.to_str().unwrap()])
        .output()
        .expect("lint dir deny-warnings");
    assert_eq!(deny_all.status.code(), Some(1));
    let deny_stderr = String::from_utf8_lossy(&deny_all.stderr);
    assert!(
        deny_stderr.contains("error[W0202]"),
        "stderr: {deny_stderr}"
    );

    // `-D warnings` also fails with exit 1.
    let dash_d = Command::new(BIN)
        .args(["--no-std-schema", "-D", "warnings", dir.to_str().unwrap()])
        .output()
        .expect("lint dir -D warnings");
    assert_eq!(dash_d.status.code(), Some(1));

    // `--allow W0202 --deny-warnings` suppresses W0202 and exits 0.
    let allowed = Command::new(BIN)
        .args([
            "--no-std-schema",
            "--deny-warnings",
            "--allow",
            "W0202",
            dir.to_str().unwrap(),
        ])
        .output()
        .expect("lint dir allow W0202");
    assert_eq!(allowed.status.code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn all_w0201_through_w0210_rules_trigger_accurately() {
    // W0201: naming_convention (bad component, bad sys, bad const)
    let w0201_src = "\
module demo::w0201;
const bad_const: i32 = 1;
component bad_comp { x: f32 = 0.0 }
sys BadSys {
    let _v = bad_const;
    query(c: &bad_comp).count();
}
schedule Update { BadSys }
";
    let out = run_stdin(
        &["--no-std-schema", "--deny", "naming_convention"],
        w0201_src,
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error[W0201]"), "stderr: {err}");
    assert!(err.contains("bad_const"));
    assert!(err.contains("bad_comp"));
    assert!(err.contains("BadSys"));

    // W0202: empty_system
    let w0202_src = "\
module demo::w0202;
sys noop {}
schedule Update { noop }
";
    let out = run_stdin(&["--no-std-schema", "--deny", "W0202"], w0202_src);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error[W0202]"));

    // W0203: unscheduled_system
    let w0203_src = "\
module demo::w0203;
component Pos { x: f32 = 0.0 }
sys orphan {
    query(p: &Pos).count();
}
";
    let out = run_stdin(&["--no-std-schema", "--deny", "W0203"], w0203_src);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error[W0203]"));

    // W0204: redundant_par
    let w0204_src = "\
module demo::w0204;
@par
sys no_par_query {
    let _x = 1;
}
schedule Update { no_par_query }
";
    let out = run_stdin(&["--no-std-schema", "--deny", "W0204"], w0204_src);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error[W0204]"));

    // W0205: unused_extern
    let w0205_src = "\
module demo::w0205;
extern component Transform;
sys tick {
    let _x = 1;
}
schedule Update { tick }
";
    let out = run_stdin(&["--deny", "W0205"], w0205_src);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error[W0205]"));

    // W0206: boolean_comparison & W0207: self_comparison
    let w0206_w0207_src = "\
module demo::w0206;
sys check {
    let a = true;
    let _b = a == true;
    let x = 5;
    let _c = x == x;
}
schedule Update { check }
";
    let out = run_stdin(
        &["--no-std-schema", "--deny", "W0206", "--deny", "W0207"],
        w0206_w0207_src,
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error[W0206]"), "stderr: {err}");
    assert!(err.contains("error[W0207]"), "stderr: {err}");

    // W0208: missing_module_header
    let w0208_src = "\
sys tick {
    let _x = 1;
}
schedule Update { tick }
";
    let out = run_stdin(&["--no-std-schema", "--deny", "W0208"], w0208_src);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error[W0208]"));

    // W0209: unnecessary_mut & W0210: dead_code_after_return
    let w0209_w0210_src = "\
module demo::w0209;
fn helper(v: i32) -> i32 {
    let mut x = v + 1;
    return x;
    let _dead = 2;
}
sys tick {
    let _r = helper(1);
}
schedule Update { tick }
";
    let out = run_stdin(
        &["--no-std-schema", "--deny", "W0209", "--deny", "W0210"],
        w0209_w0210_src,
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error[W0209]"), "stderr: {err}");
    assert!(err.contains("error[W0210]"), "stderr: {err}");
}

#[test]
fn empty_stdin_and_non_utf8_file_edge_cases() {
    // Empty stdin -> W0208 missing_module_header (warn by default, exit 1 under --deny-warnings)
    let empty_out = run_stdin(&["--no-std-schema", "--deny-warnings"], "");
    assert_eq!(empty_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&empty_out.stderr).contains("W0208"),
        "stderr: {}",
        String::from_utf8_lossy(&empty_out.stderr)
    );

    // Non-UTF-8 file bytes -> exit 1 cleanly
    let dir = make_temp_dir("non_utf8");
    let bad_file = dir.join("bad_utf8.kratu");
    fs::write(&bad_file, [0xff_u8, 0xfe, 0xfd, 0x80]).expect("write non-utf8");
    let out = Command::new(BIN)
        .arg(&bad_file)
        .output()
        .expect("run on non-utf8");
    assert_eq!(out.status.code(), Some(1));
    assert!(!out.stderr.is_empty());
    let _ = fs::remove_dir_all(&dir);
}
