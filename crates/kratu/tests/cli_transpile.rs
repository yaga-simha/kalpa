//! Integration tests for the standalone `kratu-transpile` CLI binary.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Path to the compiled `kratu-transpile` binary provided by Cargo.
const BIN: &str = env!("CARGO_BIN_EXE_kratu-transpile");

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
        "kratu_cli_transpile_{label}_{}_{id}",
        std::process::id()
    ));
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
    assert!(help_stdout.contains("--out-dir"));
    assert!(help_stdout.contains("--check"));
    assert!(help_stdout.contains("--deny-warnings"));
    assert!(help_stdout.contains("--no-std-schema"));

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
        format!("kratu-transpile {}", env!("CARGO_PKG_VERSION"))
    );

    let short_version = Command::new(BIN).arg("-V").output().expect("run -V");
    assert_eq!(short_version.status.code(), Some(0));
    assert_eq!(version.stdout, short_version.stdout);
}

#[test]
fn transpile_ecs_queries_to_stdout_and_output_file() {
    let ecs = workspace_root().join("examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");

    // 1. Stdout mode (also passes `rustfmt --edition 2024 --check`)
    let out = Command::new(BIN)
        .arg(&ecs)
        .output()
        .expect("transpile 01_ecs_queries.kratu to stdout");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rust_stdout = String::from_utf8(out.stdout).expect("valid utf-8 stdout");
    assert!(rust_stdout.contains("#![forbid(unsafe_code)]"));
    assert!(rust_stdout.contains("FeaturesEcsQueriesPlugin"));
    assert!(rust_stdout.contains("kalpa_sync"));
    assert!(!rust_stdout.contains("kalpa_runtime"));
    assert!(!rust_stdout.contains("CmdBuf"));
    if let Ok(mut fmt_child) = Command::new("rustfmt")
        .args(["--edition", "2024", "--check"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = fmt_child.stdin.take() {
            let _ = stdin.write_all(rust_stdout.as_bytes());
        }
        let fmt_out = fmt_child.wait_with_output().expect("wait rustfmt");
        assert!(
            fmt_out.status.success(),
            "CLI output failed rustfmt --check:\n{}",
            String::from_utf8_lossy(&fmt_out.stdout)
        );
    }

    // 1b. `--no-fmt` mode succeeds cleanly without invoking rustfmt
    let no_fmt_out = Command::new(BIN)
        .arg("--no-fmt")
        .arg(&ecs)
        .output()
        .expect("transpile 01_ecs_queries.kratu with --no-fmt");
    assert_eq!(no_fmt_out.status.code(), Some(0));
    let no_fmt_rust = String::from_utf8(no_fmt_out.stdout).expect("valid utf-8");
    assert!(no_fmt_rust.contains("FeaturesEcsQueriesPlugin"));

    // 2. `-o <nested/path.rs>` mode (creates parent directories)
    let tmp = make_temp_dir("ecs_output");
    let out_file = tmp.join("nested/generated/ecs_queries.rs");
    let out = Command::new(BIN)
        .arg(&ecs)
        .arg("-o")
        .arg(&out_file)
        .output()
        .expect("transpile 01_ecs_queries.kratu with -o");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
    let file_contents = fs::read_to_string(&out_file).expect("read generated ecs_queries.rs");
    assert_eq!(file_contents, rust_stdout);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn transpile_arena_pure_ecs_rust() {
    let arena = workspace_root().join("examples/sandbox/tests/fixtures/arena.kratu");

    let out = Command::new(BIN)
        .arg(&arena)
        .output()
        .expect("transpile arena.kratu");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rust = String::from_utf8(out.stdout).expect("valid utf-8");
    assert!(rust.contains("#![forbid(unsafe_code)]"));
    assert!(rust.contains("DemoArenaPlugin"));
    assert!(!rust.contains("kalpa_sync"));
    assert!(!rust.contains("kalpa_abi"));
    assert!(!rust.contains("kalpa_runtime"));
    assert!(!rust.contains("CmdBuf"));
}

#[test]
fn transpile_stdin_to_stdout() {
    let script = "\
module demo::stdin_test;
component Vel { speed: f32 = 1.0 }
sys tick {
    query(v: &mut Vel).update(|c| { c.v.speed += 1.0; });
}
schedule Update { tick }
";

    let mut child = Command::new(BIN)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kratu-transpile -");

    child
        .stdin
        .as_mut()
        .expect("piped stdin")
        .write_all(script.as_bytes())
        .expect("write script to stdin");

    let out = child.wait_with_output().expect("wait on stdin child");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rust = String::from_utf8(out.stdout).expect("valid utf-8");
    assert!(rust.contains("#![forbid(unsafe_code)]"));
    assert!(rust.contains("DemoStdinTestPlugin"));
}

#[test]
fn transpile_out_dir_multiple_files_and_directory() {
    let root = workspace_root();
    let ecs = root.join("examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
    let arena = root.join("examples/sandbox/tests/fixtures/arena.kratu");

    // Multiple explicit files with --out-dir
    let tmp_multi = make_temp_dir("out_dir_multi");
    let out_dir = tmp_multi.join("gen");
    let out = Command::new(BIN)
        .arg("--out-dir")
        .arg(&out_dir)
        .arg(&ecs)
        .arg(&arena)
        .output()
        .expect("run --out-dir with multiple files");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ecs_rs = fs::read_to_string(out_dir.join("01_ecs_queries.rs")).expect("01_ecs_queries.rs generated");
    let arena_rs = fs::read_to_string(out_dir.join("arena.rs")).expect("arena.rs generated");
    assert!(ecs_rs.contains("FeaturesEcsQueriesPlugin"));
    assert!(arena_rs.contains("DemoArenaPlugin"));
    let _ = fs::remove_dir_all(&tmp_multi);

    // Directory input with --out-dir (including nested subdirectory)
    let tmp_dir = make_temp_dir("out_dir_scan");
    let in_dir = tmp_dir.join("scripts");
    let nested = in_dir.join("nested");
    fs::create_dir_all(&nested).expect("create nested input dir");
    fs::write(
        in_dir.join("alpha.kratu"),
        "module demo::alpha;\nsys a {}\nschedule Update { a }\n",
    )
    .expect("write alpha.kratu");
    fs::write(
        nested.join("beta.kratu"),
        "module demo::beta;\nsys b {}\nschedule Update { b }\n",
    )
    .expect("write beta.kratu");
    // Non-kratu file should be ignored.
    fs::write(in_dir.join("notes.txt"), "ignored").expect("write notes.txt");

    let gen_dir = tmp_dir.join("out");
    let out = Command::new(BIN)
        .arg("--out-dir")
        .arg(&gen_dir)
        .arg(&in_dir)
        .output()
        .expect("run --out-dir with directory input");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let alpha_rs = fs::read_to_string(gen_dir.join("alpha.rs")).expect("alpha.rs generated");
    let beta_rs = fs::read_to_string(gen_dir.join("beta.rs")).expect("beta.rs generated");
    assert!(alpha_rs.contains("DemoAlphaPlugin"));
    assert!(beta_rs.contains("DemoBetaPlugin"));
    assert!(!gen_dir.join("notes.rs").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn check_mode_writes_no_output() {
    let ecs = workspace_root().join("examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
    let tmp = make_temp_dir("check_mode");
    let out_file = tmp.join("should_not_exist.rs");

    let out = Command::new(BIN)
        .arg("--check")
        .arg("-o")
        .arg(&out_file)
        .arg(&ecs)
        .output()
        .expect("run --check");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
    assert!(!out_file.exists());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn no_std_schema_rejects_host_externs() {
    let physics = workspace_root().join("examples/sandbox/assets/scripts/features/10_physics_avian3d.kratu");

    let out = Command::new(BIN)
        .arg("--no-std-schema")
        .arg("--check")
        .arg(&physics)
        .output()
        .expect("run --no-std-schema on 10_physics_avian3d.kratu");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error["));
}

#[test]
fn error_cases_and_exit_codes() {
    let tmp = make_temp_dir("errors");

    // 1. Syntax error -> exit 1 with rendered diagnostic on stderr
    let bad_syntax = tmp.join("syntax_err.kratu");
    fs::write(&bad_syntax, "module demo::bad;\nsys broken( { }\n").expect("write syntax_err");
    let out = Command::new(BIN)
        .arg(&bad_syntax)
        .output()
        .expect("run on syntax error");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error["));
    assert!(stderr.contains("--> "));

    // 2. Semantic error (unbounded `while` loop) -> exit 1
    let bad_sema = tmp.join("sema_err.kratu");
    fs::write(
        &bad_sema,
        "module demo::sema;\nsys bad { while true {} }\nschedule Update { bad }\n",
    )
    .expect("write sema_err");
    let out = Command::new(BIN)
        .arg(&bad_sema)
        .output()
        .expect("run on semantic error");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error["));
    assert!(stderr.contains("--> "));

    // 3. Missing file -> exit 1
    let missing = tmp.join("does_not_exist.kratu");
    let out = Command::new(BIN)
        .arg(&missing)
        .output()
        .expect("run on missing file");
    assert_eq!(out.status.code(), Some(1));
    assert!(!out.stderr.is_empty());

    // 4. Invalid flag -> exit 2
    let out = Command::new(BIN)
        .arg("--bogus-flag")
        .output()
        .expect("run with invalid flag");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown option"));

    // 5. Conflicting `-o` and `--out-dir` -> exit 2
    let out = Command::new(BIN)
        .arg("-o")
        .arg(tmp.join("a.rs"))
        .arg("--out-dir")
        .arg(tmp.join("dir"))
        .arg(&bad_syntax)
        .output()
        .expect("run with -o and --out-dir");
    assert_eq!(out.status.code(), Some(2));

    // 6. `-o` with multiple inputs -> exit 2
    let out = Command::new(BIN)
        .arg("-o")
        .arg(tmp.join("a.rs"))
        .arg(&bad_syntax)
        .arg(&bad_sema)
        .output()
        .expect("run with -o and multiple inputs");
    assert_eq!(out.status.code(), Some(2));

    // 7. `--deny-warnings` on a script with a warning (W0104 >64B dense component) -> exit 1
    let warn_script = tmp.join("warn.kratu");
    fs::write(
        &warn_script,
        "\
module demo::warn_test;
component HugeDense { payload: [f32; 20] = [0.0; 20] }
sys touch {
    query(h: &HugeDense).count();
}
schedule Update { touch }
",
    )
    .expect("write warn.kratu");

    // Without --deny-warnings: succeeds (exit 0) and prints warning on stderr
    let out_warn = Command::new(BIN)
        .arg("--check")
        .arg(&warn_script)
        .output()
        .expect("run warn script without --deny-warnings");
    assert_eq!(out_warn.status.code(), Some(0));
    let warn_stderr = String::from_utf8_lossy(&out_warn.stderr);
    assert!(warn_stderr.contains("warning[W0104]"));

    // With --quiet: succeeds (exit 0) and suppresses warning on stderr
    let out_quiet = Command::new(BIN)
        .arg("--check")
        .arg("--quiet")
        .arg(&warn_script)
        .output()
        .expect("run warn script with --quiet");
    assert_eq!(out_quiet.status.code(), Some(0));
    assert!(out_quiet.stderr.is_empty());

    // With --deny-warnings: fails (exit 1)
    let out_deny = Command::new(BIN)
        .arg("--check")
        .arg("--deny-warnings")
        .arg(&warn_script)
        .output()
        .expect("run warn script with --deny-warnings");
    assert_eq!(out_deny.status.code(), Some(1));
    let deny_stderr = String::from_utf8_lossy(&out_deny.stderr);
    assert!(deny_stderr.contains("warning[W0104]"));
    assert!(deny_stderr.contains("--deny-warnings"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_edge_cases_empty_stdin_non_utf8_no_fmt_out_dir_and_stem_collision() {
    // 1. Empty stdin -> exit 1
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

    // 2. Non-UTF-8 file bytes -> exit 1
    let tmp = make_temp_dir("edge_cases");
    let bad_file = tmp.join("bad_utf8.kratu");
    fs::write(&bad_file, [0xff_u8, 0xfe, 0xfd, 0x80]).expect("write non-utf8");
    let bad_res = Command::new(BIN)
        .arg(&bad_file)
        .output()
        .expect("run on non-utf8");
    assert_eq!(bad_res.status.code(), Some(1));
    assert!(!bad_res.stderr.is_empty());

    // 3. `--no-fmt --out-dir` writes unformatted Rust cleanly
    let in_no_fmt = tmp.join("no_fmt_in");
    let out_no_fmt = tmp.join("no_fmt_out");
    fs::create_dir_all(&in_no_fmt).expect("mkdir");
    fs::write(
        in_no_fmt.join("solo.kratu"),
        "module demo::solo;\nsys s {}\nschedule Update { s }\n",
    )
    .expect("write solo.kratu");
    let no_fmt_res = Command::new(BIN)
        .args(["--no-fmt", "--out-dir"])
        .arg(&out_no_fmt)
        .arg(&in_no_fmt)
        .output()
        .expect("run --no-fmt --out-dir");
    assert_eq!(no_fmt_res.status.code(), Some(0));
    let solo_rs = fs::read_to_string(out_no_fmt.join("solo.rs")).expect("read solo.rs");
    assert!(solo_rs.contains("DemoSoloPlugin"));

    // 4. Directory scan with colliding stems (`a/foo.kratu` vs `b/foo.kratu`) must not overwrite
    let col_in = tmp.join("collision_in");
    let col_out = tmp.join("collision_out");
    fs::create_dir_all(col_in.join("a")).expect("mkdir a");
    fs::create_dir_all(col_in.join("b")).expect("mkdir b");
    fs::write(
        col_in.join("a/foo.kratu"),
        "module demo::foo_a;\nsys sa {}\nschedule Update { sa }\n",
    )
    .expect("write a/foo.kratu");
    fs::write(
        col_in.join("b/foo.kratu"),
        "module demo::foo_b;\nsys sb {}\nschedule Update { sb }\n",
    )
    .expect("write b/foo.kratu");
    let col_res = Command::new(BIN)
        .arg("--out-dir")
        .arg(&col_out)
        .arg(&col_in)
        .output()
        .expect("run --out-dir on colliding stems");
    assert_eq!(col_res.status.code(), Some(0));

    let mut emitted_contents = Vec::new();
    fn collect_rs(dir: &Path, out: &mut Vec<String>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                collect_rs(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(fs::read_to_string(&p).expect("read emitted rs"));
            }
        }
    }
    collect_rs(&col_out, &mut emitted_contents);
    assert_eq!(
        emitted_contents.len(),
        2,
        "expected 2 distinct .rs outputs for a/foo.kratu and b/foo.kratu"
    );
    assert!(
        emitted_contents
            .iter()
            .any(|s| s.contains("DemoFooAPlugin"))
    );
    assert!(
        emitted_contents
            .iter()
            .any(|s| s.contains("DemoFooBPlugin"))
    );

    let _ = fs::remove_dir_all(&tmp);
}
