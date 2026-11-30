#![forbid(unsafe_code)]
//! Standalone Clippy-style CLI linter (`kratu-lint`) for Kratu (`.kratu`) ECS scripts.
//!
//! # Intent
//! Provide a zero-Bevy, zero-extra-dependency command-line linter that parses, semantically
//! analyzes, and checks `.kratu` scripts for built-in warnings (`W0101`–`W0104`) and Clippy-style
//! lints (`W0201`–`W0210`), rendering Rustc-style diagnostics to stderr.
//!
//! # Exit Codes
//! - `0`: All inputs linted cleanly (or `--list-lints` / `--help` / `--version`).
//! - `1`: Errors, denied warnings (`--deny-warnings` / `--deny`), or I/O error.
//! - `2`: CLI usage / argument error.

use std::env;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use kratu::lint::{ALL_LINTS, LintConfig, LintLevel, find_lint_rule, lint_kratu};
use kratu::{HostSchema, Severity};

/// Usage text printed for `-h` / `--help`.
const HELP_TEXT: &str = "\
kratu-lint - Clippy-style static linter for Kratu (.kratu) ECS scripts

USAGE:
    kratu-lint [OPTIONS] <INPUT>...

ARGS:
    <INPUT>...    One or more .kratu files, `-` for stdin, or directories (scanned recursively)

OPTIONS:
        --deny-warnings          Treat all warnings as fatal errors (exit 1)
    -D <LINT>                    Deny a lint or `warnings` (e.g. `-D warnings`, `-D W0201`)
        --allow <CODE|NAME>      Allow (suppress) a specific lint (repeatable)
        --warn <CODE|NAME>       Set a specific lint to warning level (repeatable)
        --deny <CODE|NAME>       Promote a specific lint to error level (repeatable)
        --manifest <PATH>        Load HostSchema from a schema_manifest.json file (default: auto-discover .kalpa/schema_manifest.json)
        --no-std-schema          Use empty HostSchema::default() instead of discovered/standard HostSchema
        --list-lints             Print all lint codes, names, default levels, and descriptions
    -q, --quiet                  Suppress warning output on stderr (errors are still printed)
    -h, --help                   Print this help message and exit
    -V, --version                Print version information and exit

EXIT CODES:
    0    Success (no errors and no denied warnings)
    1    Parse/sema error, denied lint/warning, or I/O error
    2    CLI usage error

EXAMPLES:
    kratu-lint examples/sandbox/tests/fixtures/arena.kratu
    kratu-lint --deny-warnings examples/sandbox/assets/scripts/
    kratu-lint --allow W0203 --deny naming_convention script.kratu
    cat script.kratu | kratu-lint -
";

/// Parsed command-line options for `kratu-lint`.
struct CliArgs {
    inputs: Vec<String>,
    config: LintConfig,
    manifest: Option<PathBuf>,
    no_std_schema: bool,
    quiet: bool,
}

/// Result of parsing `std::env::args()`.
enum ParseOutcome {
    Run(CliArgs),
    ListLints,
    Help,
    Version,
    UsageError(String),
}

/// Resolved input source after expanding directory arguments.
enum InputSource {
    Stdin,
    File(PathBuf),
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::from(0),
        Err(code) => ExitCode::from(code),
    }
}

/// Top-level driver returning `Ok(())` on success or `Err(exit_code)` (`1` or `2`).
fn run() -> Result<(), u8> {
    let args = match parse_args(env::args().skip(1)) {
        ParseOutcome::Help => {
            let _ = write!(io::stdout().lock(), "{HELP_TEXT}");
            return Ok(());
        }
        ParseOutcome::Version => {
            let _ = writeln!(
                io::stdout().lock(),
                "kratu-lint {}",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
        ParseOutcome::ListLints => {
            let mut stdout = io::stdout().lock();
            for rule in ALL_LINTS {
                let level = match rule.default_level {
                    LintLevel::Allow => "allow",
                    LintLevel::Warn => "warn",
                    LintLevel::Deny => "deny",
                };
                let _ = writeln!(
                    stdout,
                    "{:<6} {:<24} {:<6} {}",
                    rule.code, rule.name, level, rule.description
                );
            }
            return Ok(());
        }
        ParseOutcome::UsageError(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run `kratu-lint --help` for usage information.");
            return Err(2);
        }
        ParseOutcome::Run(cli) => cli,
    };

    let resolved = resolve_inputs(&args.inputs)?;
    let schema = if args.no_std_schema {
        HostSchema::default()
    } else if let Some(manifest_path) = &args.manifest {
        match HostSchema::load_manifest(manifest_path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("error: {err}");
                return Err(1);
            }
        }
    } else {
        let probe_paths: Vec<&Path> = resolved
            .iter()
            .filter_map(|src| match src {
                InputSource::File(path) => Some(path.as_path()),
                InputSource::Stdin => None,
            })
            .collect();
        match HostSchema::load_discovered_or_standard(&probe_paths) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("error: {err}");
                return Err(1);
            }
        }
    };

    let mut had_error = false;
    for source_kind in &resolved {
        if process_input(source_kind, &args, &schema).is_err() {
            had_error = true;
        }
    }

    if had_error { Err(1) } else { Ok(()) }
}

/// Parses CLI arguments using only `std` (zero external argument-parsing crates).
fn parse_args<I>(iter: I) -> ParseOutcome
where
    I: IntoIterator<Item = String>,
{
    let mut args = iter.into_iter();
    let mut inputs = Vec::new();
    let mut config = LintConfig::default();
    let mut manifest: Option<PathBuf> = None;
    let mut no_std_schema = false;
    let mut quiet = false;
    let mut positional_only = false;

    while let Some(arg) = args.next() {
        if positional_only {
            inputs.push(arg);
            continue;
        }

        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => return ParseOutcome::Help,
            "-V" | "--version" => return ParseOutcome::Version,
            "--list-lints" => return ParseOutcome::ListLints,
            "--deny-warnings" => config.deny_warnings = true,
            "--no-std-schema" => no_std_schema = true,
            "--manifest" => match args.next() {
                Some(val) if !val.is_empty() => manifest = Some(PathBuf::from(val)),
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--manifest` requires a <PATH>".into(),
                    );
                }
            },
            "-q" | "--quiet" => quiet = true,
            "-D" => match args.next() {
                Some(val) if val == "warnings" => config.deny_warnings = true,
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Deny) {
                        return ParseOutcome::UsageError(err);
                    }
                }
                _ => {
                    return ParseOutcome::UsageError(
                        "option `-D` requires `warnings` or a <CODE|NAME>".into(),
                    );
                }
            },
            "--allow" => match args.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Allow) {
                        return ParseOutcome::UsageError(err);
                    }
                }
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--allow` requires a <CODE|NAME>".into(),
                    );
                }
            },
            "--warn" => match args.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Warn) {
                        return ParseOutcome::UsageError(err);
                    }
                }
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--warn` requires a <CODE|NAME>".into(),
                    );
                }
            },
            "--deny" => match args.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Deny) {
                        return ParseOutcome::UsageError(err);
                    }
                }
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--deny` requires a <CODE|NAME>".into(),
                    );
                }
            },
            "-" => inputs.push(arg),
            other if other.starts_with("--manifest=") => {
                let val = &other["--manifest=".len()..];
                if val.is_empty() {
                    return ParseOutcome::UsageError(
                        "option `--manifest=` requires a non-empty <PATH>".into(),
                    );
                }
                manifest = Some(PathBuf::from(val));
            }
            other if other.starts_with("--allow=") => {
                let val = &other["--allow=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Allow) {
                    return ParseOutcome::UsageError(err);
                }
            }
            other if other.starts_with("--warn=") => {
                let val = &other["--warn=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Warn) {
                    return ParseOutcome::UsageError(err);
                }
            }
            other if other.starts_with("--deny=") => {
                let val = &other["--deny=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Deny) {
                    return ParseOutcome::UsageError(err);
                }
            }
            other if other.starts_with('-') => {
                return ParseOutcome::UsageError(format!("unknown option `{other}`"));
            }
            _ => inputs.push(arg),
        }
    }

    if inputs.is_empty() {
        return ParseOutcome::UsageError("missing required <INPUT> argument".into());
    }
    if no_std_schema && manifest.is_some() {
        return ParseOutcome::UsageError(
            "cannot combine `--no-std-schema` with `--manifest`".into(),
        );
    }

    ParseOutcome::Run(CliArgs {
        inputs,
        config,
        manifest,
        no_std_schema,
        quiet,
    })
}

/// Validates and applies a `--allow`/`--warn`/`--deny` override to `config`.
fn apply_lint_override(config: &mut LintConfig, raw: &str, level: LintLevel) -> Result<(), String> {
    if raw.is_empty() {
        return Err("lint name/code cannot be empty".into());
    }
    let Some(rule) = find_lint_rule(raw) else {
        return Err(format!(
            "unknown lint `{raw}`; run `kratu-lint --list-lints` to see available lints"
        ));
    };
    match level {
        LintLevel::Allow => {
            config.allow(rule.code);
        }
        LintLevel::Warn => {
            config.warn(rule.code);
        }
        LintLevel::Deny => {
            config.deny(rule.code);
        }
    }
    Ok(())
}

/// Validates and expands input arguments (including recursive directory scans for `*.kratu`).
fn resolve_inputs(inputs: &[String]) -> Result<Vec<InputSource>, u8> {
    let mut resolved = Vec::new();
    for raw in inputs {
        if raw == "-" {
            resolved.push(InputSource::Stdin);
            continue;
        }
        let path = PathBuf::from(raw);
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("error: failed to read `{}`: {err}", path.display());
                return Err(1);
            }
        };
        if meta.is_dir() {
            let mut found = Vec::new();
            collect_kratu_files(&path, &mut found)?;
            found.sort();
            if found.is_empty() {
                eprintln!(
                    "error: no `.kratu` files found in directory `{}`",
                    path.display()
                );
                return Err(1);
            }
            for file in found {
                resolved.push(InputSource::File(file));
            }
        } else {
            resolved.push(InputSource::File(path));
        }
    }
    Ok(resolved)
}

/// Recursively collects all `*.kratu` files under `dir`.
fn collect_kratu_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), u8> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            eprintln!("error: failed to read directory `{}`: {err}", dir.display());
            return Err(1);
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error: failed to read entry in `{}`: {err}", dir.display());
                return Err(1);
            }
        };
        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) => {
                eprintln!("error: failed to inspect `{}`: {err}", path.display());
                return Err(1);
            }
        };
        if file_type.is_dir() {
            collect_kratu_files(&path, out)?;
        } else if file_type.is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some("kratu")
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Lints a single input source and renders diagnostics to stderr.
fn process_input(input: &InputSource, args: &CliArgs, schema: &HostSchema) -> Result<(), ()> {
    let (label, source) = match input {
        InputSource::Stdin => {
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("error: failed to read stdin: {err}");
                return Err(());
            }
            ("<stdin>".to_string(), buf)
        }
        InputSource::File(path) => match fs::read_to_string(path) {
            Ok(content) => (path.display().to_string(), content),
            Err(err) => {
                eprintln!("error: failed to read `{}`: {err}", path.display());
                return Err(());
            }
        },
    };

    let report = lint_kratu(&source, schema, &args.config);
    for diag in &report.diagnostics {
        if diag.severity == Severity::Warning && args.quiet {
            continue;
        }
        eprint!("{}", diag.render(&label, &source));
    }

    if report.error_count > 0 {
        Err(())
    } else {
        Ok(())
    }
}
