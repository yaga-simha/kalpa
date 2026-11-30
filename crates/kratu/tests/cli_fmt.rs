//! Integration tests for the standalone `kratu-fmt` CLI binary.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Path to the compiled `kratu-fmt` binary provided by Cargo.
const BIN: &str = env!("CARGO_BIN_EXE_kratu-fmt");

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
    let dir =
        std::env::temp_dir().join(format!("kratu_cli_fmt_{label}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn help_and_version_exit_zero() {
    let help = Command::new(BIN)
        .arg("--help")
        .output()
        .expect("run --help");
    assert_eq!(help.status.code(), Some(0));
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(help_stdout.contains("USAGE:"));
    assert!(help_stdout.contains("--check"));
    assert!(help_stdout.contains("--stdout"));
    assert!(help_stdout.contains("--diff"));

    let short_help = Command::new(BIN).arg("-h").output().expect("run -h");
    assert_eq!(short_help.status.code(), Some(0));
    assert_eq!(help.stdout, short_help.stdout);

    let version = Command::new(BIN)
        .arg("--version")
        .output()
        .expect("run --version");
    assert_eq!(version.status.code(), Some(0));
    let version_stdout = String::from_utf8_lossy(&version.stdout);
    assert_eq!(
        version_stdout.trim(),
        format!("kratu-fmt {}", env!("CARGO_PKG_VERSION"))
    );

    let short_version = Command::new(BIN).arg("-V").output().expect("run -V");
    assert_eq!(short_version.status.code(), Some(0));
    assert_eq!(version.stdout, short_version.stdout);
}

#[test]
fn stdin_formatting_and_check() {
    let messy = "module   demo::stdin;\nsys  tick{\nlet x=1+2;\n}\n";
    let mut child = Command::new(BIN)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kratu-fmt -");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(messy.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait kratu-fmt -");
    assert_eq!(out.status.code(), Some(0));
    let formatted = String::from_utf8(out.stdout).expect("utf-8 stdout");
    assert_eq!(
        formatted,
        "module demo::stdin;\nsys tick {\n    let x = 1 + 2;\n}\n"
    );

    // Check mode on already-formatted stdin exits 0
    let mut check_ok = Command::new(BIN)
        .args(["--check", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --check -");
    check_ok
        .stdin
        .take()
        .expect("stdin")
        .write_all(formatted.as_bytes())
        .expect("write stdin");
    let ok_out = check_ok.wait_with_output().expect("wait --check -");
    assert_eq!(ok_out.status.code(), Some(0));
}

#[test]
fn in_place_check_diff_and_stdout_modes() {
    let tmp = make_temp_dir("modes");
    let file = tmp.join("sample.kratu");
    let messy = "// comment\nmodule   demo::sample;\n\n\n\nsys  tick{\nlet   a=1+2;\n}\n";
    fs::write(&file, messy).expect("write messy file");

    // --stdout does not modify file
    let stdout_res = Command::new(BIN)
        .arg("--stdout")
        .arg(&file)
        .output()
        .expect("run --stdout");
    assert_eq!(stdout_res.status.code(), Some(0));
    let formatted = String::from_utf8(stdout_res.stdout).expect("utf-8");
    assert_eq!(
        formatted,
        "// comment\nmodule demo::sample;\n\nsys tick {\n    let a = 1 + 2;\n}\n"
    );
    assert_eq!(fs::read_to_string(&file).expect("read"), messy);

    // --check reports file and exits 1
    let check_fail = Command::new(BIN)
        .arg("--check")
        .arg(&file)
        .output()
        .expect("run --check");
    assert_eq!(check_fail.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&check_fail.stdout).contains("sample.kratu"));

    // --diff prints unified diff and exits 1 without modifying file
    let diff_res = Command::new(BIN)
        .arg("--diff")
        .arg(&file)
        .output()
        .expect("run --diff");
    assert_eq!(diff_res.status.code(), Some(1));
    let diff_out = String::from_utf8_lossy(&diff_res.stdout);
    assert!(diff_out.contains("--- "));
    assert!(diff_out.contains("+++ "));
    assert!(diff_out.contains("-module   demo::sample;"));
    assert!(diff_out.contains("+module demo::sample;"));
    assert_eq!(fs::read_to_string(&file).expect("read"), messy);

    // Default in-place formats file and exits 0
    let inplace = Command::new(BIN).arg(&file).output().expect("run in-place");
    assert_eq!(inplace.status.code(), Some(0));
    assert_eq!(fs::read_to_string(&file).expect("read"), formatted);

    // --check and --diff now exit 0
    let check_ok = Command::new(BIN)
        .arg("--check")
        .arg(&file)
        .output()
        .expect("run --check after fmt");
    assert_eq!(check_ok.status.code(), Some(0));

    let diff_ok = Command::new(BIN)
        .arg("--diff")
        .arg(&file)
        .output()
        .expect("run --diff after fmt");
    assert_eq!(diff_ok.status.code(), Some(0));
    assert!(diff_ok.stdout.is_empty());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn recursive_directory_scan() {
    let tmp = make_temp_dir("dir_scan");
    let nested = tmp.join("sub");
    fs::create_dir_all(&nested).expect("create sub dir");

    let f1 = tmp.join("a.kratu");
    let f2 = nested.join("b.kratu");
    let ignored = nested.join("notes.txt");

    fs::write(&f1, "module   a;\n").expect("write a.kratu");
    fs::write(&f2, "module   b;\n").expect("write b.kratu");
    fs::write(&ignored, "not kratu").expect("write notes.txt");

    let check_before = Command::new(BIN)
        .arg("--check")
        .arg(&tmp)
        .output()
        .expect("check dir before");
    assert_eq!(check_before.status.code(), Some(1));

    let fmt_dir = Command::new(BIN).arg(&tmp).output().expect("format dir");
    assert_eq!(fmt_dir.status.code(), Some(0));

    assert_eq!(fs::read_to_string(&f1).expect("read a"), "module a;\n");
    assert_eq!(fs::read_to_string(&f2).expect("read b"), "module b;\n");
    assert_eq!(fs::read_to_string(&ignored).expect("read txt"), "not kratu");

    let check_after = Command::new(BIN)
        .arg("--check")
        .arg(&tmp)
        .output()
        .expect("check dir after");
    assert_eq!(check_after.status.code(), Some(0));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn idempotent_on_ecs_and_arena_fixtures() {
    let root = workspace_root();
    let tmp = make_temp_dir("fixtures");

    for (name, rel) in [
        (
            "01_ecs_queries.kratu",
            "examples/sandbox/assets/scripts/features/01_ecs_queries.kratu",
        ),
        ("arena.kratu", "examples/sandbox/tests/fixtures/arena.kratu"),
    ] {
        let src = fs::read_to_string(root.join(rel)).expect("read fixture");
        let copy = tmp.join(name);
        fs::write(&copy, &src).expect("write copy");

        let first = Command::new(BIN)
            .arg(&copy)
            .output()
            .expect("format fixture copy");
        assert_eq!(
            first.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&first.stderr)
        );

        let check = Command::new(BIN)
            .arg("--check")
            .arg(&copy)
            .output()
            .expect("check fixture copy after formatting");
        assert_eq!(
            check.status.code(),
            Some(0),
            "fixture {name} not idempotent"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn error_exit_codes() {
    // Exit 2: missing input
    let no_args = Command::new(BIN).output().expect("run no args");
    assert_eq!(no_args.status.code(), Some(2));

    // Exit 2: unknown option
    let bad_flag = Command::new(BIN)
        .arg("--bogus")
        .output()
        .expect("run --bogus");
    assert_eq!(bad_flag.status.code(), Some(2));

    // Exit 2: conflicting flags
    let conflict = Command::new(BIN)
        .args(["--check", "--diff", "-"])
        .output()
        .expect("run conflicting flags");
    assert_eq!(conflict.status.code(), Some(2));

    // Exit 1: missing file
    let missing = Command::new(BIN)
        .arg("/nonexistent/path/does_not_exist.kratu")
        .output()
        .expect("run missing file");
    assert_eq!(missing.status.code(), Some(1));

    // Exit 1: parse error
    let mut bad_syntax = Command::new(BIN)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bad syntax");
    bad_syntax
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"module bad;\nsys f() { while true { break; } }\n")
        .expect("write bad syntax");
    let bad_out = bad_syntax.wait_with_output().expect("wait bad syntax");
    assert_eq!(bad_out.status.code(), Some(1));
}

#[test]
fn empty_stdin_and_non_utf8_file_fail_gracefully() {
    // Empty stdin -> exit 1 (missing module header)
    let mut empty = Command::new(BIN)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn empty stdin");
    drop(empty.stdin.take());
    let empty_out = empty.wait_with_output().expect("wait empty stdin");
    assert_eq!(empty_out.status.code(), Some(1));

    // Non-UTF-8 file bytes -> exit 1 without panic
    let tmp = make_temp_dir("non_utf8");
    let bad_file = tmp.join("bad_utf8.kratu");
    fs::write(&bad_file, [0xff_u8, 0xfe, 0xfd, 0x80]).expect("write non-utf8 bytes");
    let bad_res = Command::new(BIN)
        .arg(&bad_file)
        .output()
        .expect("run on non-utf8");
    assert_eq!(bad_res.status.code(), Some(1));
    assert!(!bad_res.stderr.is_empty());
    let _ = fs::remove_dir_all(&tmp);
}
