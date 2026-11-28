//! Environment and project health diagnostics (`kalpa doctor`).
//!
//! # Intent
//! Verify Rust toolchain prerequisites (`rustc >= 1.97`, `cargo`, `rustfmt`, `clippy`),
//! optional Zed WASI targets and installed Kratu binaries, the Kalpa workspace root, and any
//! `.kratu` scripts in the current project.

use std::fs;
use std::io::{self, Write as _};
use std::path::Path;
use std::process::Command;

use kratu::{HostSchema, Severity};

use crate::scaffold::detect_kalpa_workspace_root;
use crate::workflow::collect_kratu_files;

const DOCTOR_HELP: &str = "\
kalpa doctor - Check Rust toolchain, Kratu tools, Kalpa workspace, and local scripts

USAGE:
    kalpa doctor [OPTIONS]

OPTIONS:
        --strict    Treat `[warn]` checks as failures (exit 1)
    -h, --help      Print this help message and exit
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

impl CheckStatus {
    fn tag(self) -> &'static str {
        match self {
            Self::Ok => "[ok]  ",
            Self::Warn => "[warn]",
            Self::Fail => "[fail]",
        }
    }
}

struct DoctorSummary {
    ok: usize,
    warn: usize,
    fail: usize,
}

impl DoctorSummary {
    fn new() -> Self {
        Self {
            ok: 0,
            warn: 0,
            fail: 0,
        }
    }

    fn record(&mut self, status: CheckStatus, name: &str, detail: &str) {
        match status {
            CheckStatus::Ok => self.ok += 1,
            CheckStatus::Warn => self.warn += 1,
            CheckStatus::Fail => self.fail += 1,
        }
        println!("{} {:<22} {}", status.tag(), name, detail);
    }
}

/// Runs `kalpa doctor`.
pub fn cmd_doctor(args: Vec<String>) -> Result<(), u8> {
    let mut strict = false;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{DOCTOR_HELP}");
                return Ok(());
            }
            "--strict" => strict = true,
            other => {
                eprintln!("error: unknown option `{other}` for `kalpa doctor`");
                return Err(2);
            }
        }
    }

    let mut summary = DoctorSummary::new();

    // 1. rustc >= 1.97
    match run_version_cmd("rustc", &["--version"]) {
        Some(ver) => {
            if let Some((major, minor)) = parse_rustc_major_minor(&ver) {
                if (major, minor) >= (1, 97) {
                    summary.record(CheckStatus::Ok, "rustc", &ver);
                } else {
                    summary.record(
                        CheckStatus::Fail,
                        "rustc",
                        &format!("{ver} (requires >= 1.97 for edition 2024 / Kalpa)"),
                    );
                }
            } else {
                summary.record(CheckStatus::Warn, "rustc", &ver);
            }
        }
        None => summary.record(CheckStatus::Fail, "rustc", "not found on PATH"),
    }

    // 2. cargo
    match run_version_cmd("cargo", &["--version"]) {
        Some(ver) => summary.record(CheckStatus::Ok, "cargo", &ver),
        None => summary.record(CheckStatus::Fail, "cargo", "not found on PATH"),
    }

    // 3. rustfmt & clippy
    match run_version_cmd("rustfmt", &["--version"]) {
        Some(ver) => summary.record(CheckStatus::Ok, "rustfmt", &ver),
        None => summary.record(
            CheckStatus::Warn,
            "rustfmt",
            "not found (run `rustup component add rustfmt`)",
        ),
    }
    match run_version_cmd("cargo", &["clippy", "--version"]) {
        Some(ver) => summary.record(CheckStatus::Ok, "clippy", &ver),
        None => summary.record(
            CheckStatus::Warn,
            "clippy",
            "not found (run `rustup component add clippy`)",
        ),
    }

    // 4. Optional wasm32-wasip1 target for Zed extension
    match Command::new("rustup")
        .args(["target", "list", "--installed"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if stdout.lines().any(|line| line.trim() == "wasm32-wasip1") {
                summary.record(CheckStatus::Ok, "target wasm32-wasip1", "installed");
            } else {
                summary.record(
                    CheckStatus::Warn,
                    "target wasm32-wasip1",
                    "not installed (optional; needed only to build Zed extension)",
                );
            }
        }
        _ => summary.record(
            CheckStatus::Warn,
            "rustup targets",
            "could not query `rustup target list --installed`",
        ),
    }

    // 5. Optional companion binaries on PATH
    for bin in ["kratu-lsp", "kratu-fmt", "kratu-lint", "kratu-transpile"] {
        match run_version_cmd(bin, &["--version"]) {
            Some(ver) => summary.record(CheckStatus::Ok, bin, &ver),
            None => {
                // `kratu-lsp` reads stdio and may not support `--version`, so also check PATH lookup.
                if is_on_path(bin) {
                    summary.record(CheckStatus::Ok, bin, "found on PATH");
                } else {
                    summary.record(
                        CheckStatus::Warn,
                        bin,
                        "not on PATH (optional; use `kalpa fmt/lint/transpile` or `./scripts/install-zed.sh`)",
                    );
                }
            }
        }
    }

    // 6. Kalpa workspace root
    match detect_kalpa_workspace_root() {
        Some(root) => summary.record(
            CheckStatus::Ok,
            "kalpa workspace",
            &format!("{}", root.display()),
        ),
        None => summary.record(
            CheckStatus::Warn,
            "kalpa workspace",
            "not detected locally (set KALPA_ROOT or pass --kalpa-path / --kalpa-git to `kalpa new`)",
        ),
    }

    // 7. Current project .kratu scripts if present
    let scripts_dir = Path::new("assets/scripts");
    if Path::new("Cargo.toml").is_file() && scripts_dir.is_dir() {
        let mut scripts = Vec::new();
        if collect_kratu_files(scripts_dir, &mut scripts).is_ok() {
            scripts.sort();
            if scripts.is_empty() {
                summary.record(
                    CheckStatus::Warn,
                    "project scripts",
                    "assets/scripts exists but contains no .kratu files",
                );
            } else {
                let schema = HostSchema::standard();
                let mut bad = 0usize;
                for path in &scripts {
                    match fs::read_to_string(path) {
                        Ok(src) => {
                            let parsed = kratu::parse(&src);
                            let has_parse_err = parsed
                                .diagnostics
                                .iter()
                                .any(|d| d.severity == Severity::Error);
                            if has_parse_err || kratu::analyze(&parsed, &schema).is_err() {
                                bad += 1;
                                summary.record(
                                    CheckStatus::Fail,
                                    "script check",
                                    &format!("{} failed parse/sema analysis", path.display()),
                                );
                            }
                        }
                        Err(err) => {
                            bad += 1;
                            summary.record(
                                CheckStatus::Fail,
                                "script check",
                                &format!("{}: {err}", path.display()),
                            );
                        }
                    }
                }
                if bad == 0 {
                    summary.record(
                        CheckStatus::Ok,
                        "project scripts",
                        &format!("{} .kratu script(s) analyzed cleanly", scripts.len()),
                    );
                }
            }
        }
    }

    println!(
        "\nSummary: {} ok, {} warning(s), {} failure(s)",
        summary.ok, summary.warn, summary.fail
    );

    if summary.fail > 0 || (strict && summary.warn > 0) {
        Err(1)
    } else {
        Ok(())
    }
}

fn run_version_cmd(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let first_line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(str::trim)
        .unwrap_or_default()
        .to_string();
    if first_line.is_empty() {
        None
    } else {
        Some(first_line)
    }
}

fn parse_rustc_major_minor(version_line: &str) -> Option<(u32, u32)> {
    // Expected format: "rustc 1.98.1 (...)"
    let token = version_line.split_whitespace().nth(1)?;
    let mut parts = token.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn is_on_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rustc_version_handles_stable_nightly_and_invalid_inputs() {
        assert_eq!(
            parse_rustc_major_minor("rustc 1.98.1 (abcd1234 2026-10-01)"),
            Some((1, 98))
        );
        assert_eq!(
            parse_rustc_major_minor("rustc 1.97.0-nightly (deadbeef 2026-08-15)"),
            Some((1, 97))
        );
        assert_eq!(parse_rustc_major_minor("rustc 2.0.0"), Some((2, 0)));
        assert_eq!(parse_rustc_major_minor("rustc"), None);
        assert_eq!(parse_rustc_major_minor("rustc foo.bar"), None);
        assert_eq!(parse_rustc_major_minor(""), None);
    }

    #[test]
    fn check_status_tags_and_summary_counts_are_accurate() {
        assert_eq!(CheckStatus::Ok.tag(), "[ok]  ");
        assert_eq!(CheckStatus::Warn.tag(), "[warn]");
        assert_eq!(CheckStatus::Fail.tag(), "[fail]");

        let mut summary = DoctorSummary::new();
        summary.record(CheckStatus::Ok, "rustc", "1.98");
        summary.record(CheckStatus::Ok, "cargo", "1.98");
        summary.record(CheckStatus::Warn, "kratu-fmt", "missing");
        summary.record(CheckStatus::Fail, "script", "bad syntax");
        assert_eq!(summary.ok, 2);
        assert_eq!(summary.warn, 1);
        assert_eq!(summary.fail, 1);
    }

    #[test]
    fn path_and_version_helpers_detect_cargo_and_reject_missing_tools() {
        assert!(is_on_path("cargo"));
        assert!(!is_on_path("definitely_nonexistent_kalpa_tool_xyz_12345"));
        assert!(run_version_cmd("cargo", &["--version"]).is_some());
        assert!(run_version_cmd("definitely_nonexistent_kalpa_tool_xyz_12345", &[]).is_none());
    }

    #[test]
    fn cmd_doctor_handles_help_and_unknown_options() {
        assert_eq!(cmd_doctor(vec!["--help".to_string()]), Ok(()));
        assert_eq!(cmd_doctor(vec!["-h".to_string()]), Ok(()));
        assert_eq!(cmd_doctor(vec!["--unknown-flag".to_string()]), Err(2));
        assert_eq!(cmd_doctor(vec!["unexpected-arg".to_string()]), Err(2));
    }
}
