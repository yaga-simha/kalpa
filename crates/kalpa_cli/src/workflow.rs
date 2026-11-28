//! Developer workflow subcommands: `run`, `fmt`, `lint`, and `transpile`.
//!
//! # Intent
//! Give Kalpa + Kratu project authors one unified `kalpa` CLI for running their live-reloading
//! Bevy app and formatting, linting, or graduating `.kratu` scripts into standalone Bevy Rust.

use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use kratu::lint::{ALL_LINTS, LintConfig, LintLevel, find_lint_rule, lint_kratu};
use kratu::{HostSchema, Severity};

/// Usage text for `kalpa run`.
const RUN_HELP: &str = "\
kalpa run - Run the current Kalpa + Kratu project via Cargo

USAGE:
    kalpa run [OPTIONS] [-- <APP_ARGS>...]

OPTIONS:
        --no-jit                  Run without `--features kratu-jit` (pure-Rust fallback)
        --dylib                   Enable `--features dev-dylib` for fast local Bevy relinking
        --release                 Build and run in `--release` mode
        --manifest-path <PATH>    Path to Cargo.toml (defaults to ./Cargo.toml)
    -h, --help                    Print this help message and exit
";

/// Usage text for `kalpa fmt`.
const FMT_HELP: &str = "\
kalpa fmt - Format Kratu (.kratu) scripts

USAGE:
    kalpa fmt [OPTIONS] [INPUT...]

ARGS:
    [INPUT...]    .kratu files, `-` for stdin, or directories (defaults to `assets/scripts` or `.`)

OPTIONS:
        --check       Exit 0 if all inputs are formatted, 1 if any would change
        --stdout      Print formatted output to stdout without modifying files
        --diff        Print a unified-style line diff without modifying files
    -h, --help        Print this help message and exit
";

/// Usage text for `kalpa lint`.
const LINT_HELP: &str = "\
kalpa lint - Lint Kratu (.kratu) scripts with Clippy-style static checks

USAGE:
    kalpa lint [OPTIONS] [INPUT...]

ARGS:
    [INPUT...]    .kratu files, `-` for stdin, or directories (defaults to `assets/scripts` or `.`)

OPTIONS:
        --deny-warnings          Treat all warnings as fatal errors (exit 1)
    -D <LINT>                    Deny a lint or `warnings` (e.g. `-D warnings`, `-D W0201`)
        --allow <CODE|NAME>      Allow (suppress) a specific lint (repeatable)
        --warn <CODE|NAME>       Set a specific lint to warning level (repeatable)
        --deny <CODE|NAME>       Promote a specific lint to error level (repeatable)
        --no-std-schema          Use empty HostSchema::default() instead of HostSchema::standard()
        --list-lints             Print all lint codes, names, default levels, and descriptions
    -q, --quiet                  Suppress warning output on stderr (errors are still printed)
    -h, --help                   Print this help message and exit
";

/// Usage text for `kalpa transpile`.
const TRANSPILE_HELP: &str = "\
kalpa transpile - Transpile .kratu scripts into standalone Bevy 0.20.1 Rust

USAGE:
    kalpa transpile [OPTIONS] [INPUT...]

ARGS:
    [INPUT...]    .kratu files, `-` for stdin, or directories (defaults to `assets/scripts`)

OPTIONS:
    -o, --output <PATH>    Write generated Rust to <PATH> (single input only)
        --out-dir <DIR>    Transpile inputs to <DIR>/<stem>.rs
        --check            Parse, analyze, and transpile without writing output
        --deny-warnings    Treat parse and semantic warnings as fatal errors (exit 1)
    -q, --quiet            Suppress warning output on stderr
        --no-std-schema    Use empty HostSchema::default() instead of HostSchema::standard()
        --no-fmt           Skip running rustfmt on generated Rust output
    -h, --help             Print this help message and exit
";

enum InputSource {
    Stdin,
    File(PathBuf),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FmtMode {
    InPlace,
    Check,
    Stdout,
    Diff,
}

/// Runs `kalpa run`.
pub fn cmd_run(args: Vec<String>) -> Result<(), u8> {
    let mut jit = true;
    let mut dylib = false;
    let mut release = false;
    let mut manifest_path: Option<PathBuf> = None;
    let mut passthrough: Vec<String> = Vec::new();
    let mut after_sep = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if after_sep {
            passthrough.push(arg);
            continue;
        }
        match arg.as_str() {
            "--" => after_sep = true,
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{RUN_HELP}");
                return Ok(());
            }
            "--no-jit" => jit = false,
            "--dylib" => dylib = true,
            "--release" => release = true,
            "--manifest-path" => match iter.next() {
                Some(path) if !path.is_empty() => manifest_path = Some(PathBuf::from(path)),
                _ => {
                    eprintln!("error: `--manifest-path` requires a <PATH>");
                    return Err(2);
                }
            },
            other if other.starts_with("--manifest-path=") => {
                let val = &other["--manifest-path=".len()..];
                if val.is_empty() {
                    eprintln!("error: `--manifest-path=` requires a non-empty path");
                    return Err(2);
                }
                manifest_path = Some(PathBuf::from(val));
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `kalpa run`");
                eprintln!("Run `kalpa run --help` for usage information.");
                return Err(2);
            }
            other => {
                eprintln!(
                    "error: unexpected argument `{other}` (use `-- {other}` to forward args)"
                );
                return Err(2);
            }
        }
    }

    if let Some(manifest) = &manifest_path {
        if !manifest.is_file() {
            eprintln!(
                "error: Cargo manifest not found at `{}`",
                manifest.display()
            );
            return Err(1);
        }
    } else if !Path::new("Cargo.toml").is_file() {
        eprintln!("error: no `Cargo.toml` found in the current directory");
        eprintln!("hint: run inside a Kalpa project or create one with `kalpa new <name>`");
        return Err(1);
    }

    let mut cargo_args: Vec<String> = vec!["run".to_string()];
    if let Some(manifest) = &manifest_path {
        cargo_args.push("--manifest-path".to_string());
        cargo_args.push(manifest.to_string_lossy().into_owned());
    }
    if release {
        cargo_args.push("--release".to_string());
    }

    let mut features = Vec::new();
    if jit {
        features.push("kratu-jit");
    }
    if dylib {
        features.push("dev-dylib");
    }
    if !features.is_empty() {
        cargo_args.push("--features".to_string());
        cargo_args.push(features.join(","));
    }

    if !passthrough.is_empty() {
        cargo_args.push("--".to_string());
        cargo_args.extend(passthrough);
    }

    eprintln!("==> cargo {}", cargo_args.join(" "));
    let status = match Command::new("cargo").args(&cargo_args).status() {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: failed to invoke `cargo`: {err}");
            return Err(1);
        }
    };

    if status.success() {
        Ok(())
    } else {
        let code = status
            .code()
            .and_then(|c| u8::try_from(c).ok())
            .filter(|&c| c != 0)
            .unwrap_or(1);
        Err(code)
    }
}

/// Runs `kalpa fmt`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn cmd_fmt(args: Vec<String>) -> Result<(), u8> {
    let mut inputs = Vec::new();
    let mut check = false;
    let mut stdout = false;
    let mut diff = false;
    let mut positional_only = false;

    for arg in args {
        if positional_only {
            inputs.push(arg);
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{FMT_HELP}");
                return Ok(());
            }
            "--check" => check = true,
            "--stdout" => stdout = true,
            "--diff" => diff = true,
            "-" => inputs.push(arg),
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `kalpa fmt`");
                return Err(2);
            }
            _ => inputs.push(arg),
        }
    }

    let mode_count = usize::from(check) + usize::from(stdout) + usize::from(diff);
    if mode_count > 1 {
        eprintln!("error: cannot combine `--check`, `--stdout`, and `--diff`");
        return Err(2);
    }

    let mode = if check {
        FmtMode::Check
    } else if stdout {
        FmtMode::Stdout
    } else if diff {
        FmtMode::Diff
    } else {
        FmtMode::InPlace
    };

    if inputs.is_empty() {
        inputs.push(default_script_root());
    }

    let resolved = resolve_inputs(&inputs, "fmt")?;
    let mut had_error = false;
    let mut needs_formatting = false;

    for input in &resolved {
        match process_fmt_input(input, mode) {
            Ok(changed) => {
                if changed {
                    needs_formatting = true;
                }
            }
            Err(()) => had_error = true,
        }
    }

    if had_error || (matches!(mode, FmtMode::Check | FmtMode::Diff) && needs_formatting) {
        Err(1)
    } else {
        Ok(())
    }
}

/// Runs `kalpa lint`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn cmd_lint(args: Vec<String>) -> Result<(), u8> {
    let mut inputs = Vec::new();
    let mut config = LintConfig::default();
    let mut no_std_schema = false;
    let mut quiet = false;
    let mut positional_only = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if positional_only {
            inputs.push(arg);
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{LINT_HELP}");
                return Ok(());
            }
            "--list-lints" => {
                let mut out = io::stdout().lock();
                for rule in ALL_LINTS {
                    let level = match rule.default_level {
                        LintLevel::Allow => "allow",
                        LintLevel::Warn => "warn",
                        LintLevel::Deny => "deny",
                    };
                    let _ = writeln!(
                        out,
                        "{:<6} {:<24} {:<6} {}",
                        rule.code, rule.name, level, rule.description
                    );
                }
                return Ok(());
            }
            "--deny-warnings" => config.deny_warnings = true,
            "--no-std-schema" => no_std_schema = true,
            "-q" | "--quiet" => quiet = true,
            "-D" => match iter.next() {
                Some(val) if val == "warnings" => config.deny_warnings = true,
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Deny) {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
                _ => {
                    eprintln!("error: option `-D` requires `warnings` or a <CODE|NAME>");
                    return Err(2);
                }
            },
            "--allow" => match iter.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Allow) {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
                _ => {
                    eprintln!("error: option `--allow` requires a <CODE|NAME>");
                    return Err(2);
                }
            },
            "--warn" => match iter.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Warn) {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
                _ => {
                    eprintln!("error: option `--warn` requires a <CODE|NAME>");
                    return Err(2);
                }
            },
            "--deny" => match iter.next() {
                Some(val) if !val.is_empty() => {
                    if let Err(err) = apply_lint_override(&mut config, &val, LintLevel::Deny) {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
                _ => {
                    eprintln!("error: option `--deny` requires a <CODE|NAME>");
                    return Err(2);
                }
            },
            "-" => inputs.push(arg),
            other if other.starts_with("--allow=") => {
                let val = &other["--allow=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Allow) {
                    eprintln!("error: {err}");
                    return Err(2);
                }
            }
            other if other.starts_with("--warn=") => {
                let val = &other["--warn=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Warn) {
                    eprintln!("error: {err}");
                    return Err(2);
                }
            }
            other if other.starts_with("--deny=") => {
                let val = &other["--deny=".len()..];
                if let Err(err) = apply_lint_override(&mut config, val, LintLevel::Deny) {
                    eprintln!("error: {err}");
                    return Err(2);
                }
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `kalpa lint`");
                return Err(2);
            }
            _ => inputs.push(arg),
        }
    }

    if inputs.is_empty() {
        inputs.push(default_script_root());
    }

    let resolved = resolve_inputs(&inputs, "lint")?;
    let schema = if no_std_schema {
        HostSchema::default()
    } else {
        HostSchema::standard()
    };

    let mut had_error = false;
    for input in &resolved {
        if process_lint_input(input, &config, &schema, quiet).is_err() {
            had_error = true;
        }
    }

    if had_error { Err(1) } else { Ok(()) }
}

/// Runs `kalpa transpile`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn cmd_transpile(args: Vec<String>) -> Result<(), u8> {
    let mut inputs = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut check = false;
    let mut deny_warnings = false;
    let mut quiet = false;
    let mut no_std_schema = false;
    let mut no_fmt = false;
    let mut positional_only = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if positional_only {
            inputs.push(arg);
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{TRANSPILE_HELP}");
                return Ok(());
            }
            "-o" | "--output" => match iter.next() {
                Some(path) if !path.is_empty() => output = Some(PathBuf::from(path)),
                _ => {
                    eprintln!("error: option `-o`/`--output` requires a <PATH>");
                    return Err(2);
                }
            },
            "--out-dir" => match iter.next() {
                Some(path) if !path.is_empty() => out_dir = Some(PathBuf::from(path)),
                _ => {
                    eprintln!("error: option `--out-dir` requires a <DIR>");
                    return Err(2);
                }
            },
            "--check" => check = true,
            "--deny-warnings" => deny_warnings = true,
            "-q" | "--quiet" => quiet = true,
            "--no-std-schema" => no_std_schema = true,
            "--no-fmt" => no_fmt = true,
            "-" => inputs.push(arg),
            other if other.starts_with("--output=") => {
                let val = &other["--output=".len()..];
                if val.is_empty() {
                    eprintln!("error: option `--output=` requires a non-empty path");
                    return Err(2);
                }
                output = Some(PathBuf::from(val));
            }
            other if other.starts_with("--out-dir=") => {
                let val = &other["--out-dir=".len()..];
                if val.is_empty() {
                    eprintln!("error: option `--out-dir=` requires a non-empty directory");
                    return Err(2);
                }
                out_dir = Some(PathBuf::from(val));
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `kalpa transpile`");
                return Err(2);
            }
            _ => inputs.push(arg),
        }
    }

    if output.is_some() && out_dir.is_some() {
        eprintln!("error: cannot combine `-o`/`--output` with `--out-dir`");
        return Err(2);
    }

    if inputs.is_empty() {
        if Path::new("assets/scripts").is_dir() {
            inputs.push("assets/scripts".to_string());
        } else {
            eprintln!("error: missing <INPUT> and no `assets/scripts` directory found");
            return Err(2);
        }
    }

    if output.is_some() && inputs.len() > 1 {
        eprintln!("error: `-o`/`--output` only supports a single input; use `--out-dir`");
        return Err(2);
    }

    let mut resolved = Vec::new();
    for raw in &inputs {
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
            if output.is_some() {
                eprintln!(
                    "error: cannot use `-o`/`--output` with directory input `{}`; use `--out-dir`",
                    path.display()
                );
                return Err(2);
            }
            if out_dir.is_none() && !check {
                eprintln!(
                    "error: directory input `{}` requires `--out-dir <DIR>` or `--check`",
                    path.display()
                );
                return Err(2);
            }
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
            for f in found {
                resolved.push(InputSource::File(f));
            }
        } else {
            resolved.push(InputSource::File(path));
        }
    }

    if !check
        && let Some(dir) = &out_dir
        && let Err(err) = fs::create_dir_all(dir)
    {
        eprintln!(
            "error: failed to create output directory `{}`: {err}",
            dir.display()
        );
        return Err(1);
    }

    let schema = if no_std_schema {
        HostSchema::default()
    } else {
        HostSchema::standard()
    };

    let mut had_error = false;
    let mut batch_out_paths = Vec::new();
    for input in &resolved {
        match process_transpile_input(
            input,
            output.as_deref(),
            out_dir.as_deref(),
            check,
            deny_warnings,
            quiet,
            no_fmt,
            &schema,
        ) {
            Ok(Some(written_path)) => batch_out_paths.push(written_path),
            Ok(None) => {}
            Err(()) => had_error = true,
        }
    }

    if !check && !no_fmt && out_dir.is_some() && !batch_out_paths.is_empty() {
        format_rust_batch(&batch_out_paths);
    }

    if had_error { Err(1) } else { Ok(()) }
}

/// Recursively collects all `*.kratu` files under `dir`, skipping `target` and `.git`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn collect_kratu_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), u8> {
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
            let skip = path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| name == "target" || name == ".git");
            if !skip {
                collect_kratu_files(&path, out)?;
            }
        } else if file_type.is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some("kratu")
        {
            out.push(path);
        }
    }

    Ok(())
}

fn default_script_root() -> String {
    if Path::new("assets/scripts").is_dir() {
        "assets/scripts".to_string()
    } else {
        ".".to_string()
    }
}

fn resolve_inputs(inputs: &[String], cmd_name: &str) -> Result<Vec<InputSource>, u8> {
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
                    "error: `{cmd_name}` found no `.kratu` files in directory `{}`",
                    path.display()
                );
                return Err(1);
            }
            for f in found {
                resolved.push(InputSource::File(f));
            }
        } else {
            resolved.push(InputSource::File(path));
        }
    }
    Ok(resolved)
}

fn read_input_source(input: &InputSource) -> Result<(String, String), ()> {
    match input {
        InputSource::Stdin => {
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("error: failed to read stdin: {err}");
                return Err(());
            }
            Ok(("<stdin>".to_string(), buf))
        }
        InputSource::File(path) => match fs::read_to_string(path) {
            Ok(content) => Ok((path.display().to_string(), content)),
            Err(err) => {
                eprintln!("error: failed to read `{}`: {err}", path.display());
                Err(())
            }
        },
    }
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn process_fmt_input(input: &InputSource, mode: FmtMode) -> Result<bool, ()> {
    let (label, source) = read_input_source(input)?;
    let formatted = match kratu::fmt::format_kratu(&source) {
        Ok(out) => out,
        Err(diagnostics) => {
            for diag in &diagnostics {
                eprint!("{}", diag.render(&label, &source));
            }
            return Err(());
        }
    };

    let changed = formatted != source;
    match mode {
        FmtMode::Check => {
            if changed {
                let mut stdout = io::stdout().lock();
                if let Err(err) = writeln!(stdout, "{label}") {
                    eprintln!("error: failed to write to stdout: {err}");
                    return Err(());
                }
            }
        }
        FmtMode::Stdout => {
            let mut stdout = io::stdout().lock();
            if let Err(err) = stdout.write_all(formatted.as_bytes()) {
                eprintln!("error: failed to write to stdout: {err}");
                return Err(());
            }
        }
        FmtMode::Diff => {
            if changed {
                let diff_text = render_unified_diff(&label, &source, &formatted);
                let mut stdout = io::stdout().lock();
                if let Err(err) = stdout.write_all(diff_text.as_bytes()) {
                    eprintln!("error: failed to write to stdout: {err}");
                    return Err(());
                }
            }
        }
        FmtMode::InPlace => match input {
            InputSource::Stdin => {
                let mut stdout = io::stdout().lock();
                if let Err(err) = stdout.write_all(formatted.as_bytes()) {
                    eprintln!("error: failed to write to stdout: {err}");
                    return Err(());
                }
            }
            InputSource::File(path) => {
                if changed && let Err(err) = fs::write(path, &formatted) {
                    eprintln!("error: failed to write `{}`: {err}", path.display());
                    return Err(());
                }
            }
        },
    }
    Ok(changed)
}

fn render_unified_diff(label: &str, original: &str, formatted: &str) -> String {
    let old_lines: Vec<&str> = original.lines().collect();
    let new_lines: Vec<&str> = formatted.lines().collect();

    let mut out = String::new();
    out.push_str(&format!("--- {label}\n"));
    out.push_str(&format!("+++ {label} (formatted)\n"));
    out.push_str(&format!(
        "@@ -1,{} +1,{} @@\n",
        old_lines.len(),
        new_lines.len()
    ));

    let max_len = old_lines.len().max(new_lines.len());
    for i in 0..max_len {
        match (old_lines.get(i), new_lines.get(i)) {
            (Some(a), Some(b)) if a == b => {
                out.push(' ');
                out.push_str(a);
                out.push('\n');
            }
            (Some(a), Some(b)) => {
                out.push('-');
                out.push_str(a);
                out.push('\n');
                out.push('+');
                out.push_str(b);
                out.push('\n');
            }
            (Some(a), None) => {
                out.push('-');
                out.push_str(a);
                out.push('\n');
            }
            (None, Some(b)) => {
                out.push('+');
                out.push_str(b);
                out.push('\n');
            }
            (None, None) => {}
        }
    }
    out
}

fn apply_lint_override(config: &mut LintConfig, raw: &str, level: LintLevel) -> Result<(), String> {
    if raw.is_empty() {
        return Err("lint name/code cannot be empty".into());
    }
    let Some(rule) = find_lint_rule(raw) else {
        return Err(format!(
            "unknown lint `{raw}`; run `kalpa lint --list-lints` to see available lints"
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

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn process_lint_input(
    input: &InputSource,
    config: &LintConfig,
    schema: &HostSchema,
    quiet: bool,
) -> Result<(), ()> {
    let (label, source) = read_input_source(input)?;
    let report = lint_kratu(&source, schema, config);

    for diag in &report.diagnostics {
        if quiet && diag.severity == Severity::Warning {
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

#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn process_transpile_input(
    input: &InputSource,
    output: Option<&Path>,
    out_dir: Option<&Path>,
    check: bool,
    deny_warnings: bool,
    quiet: bool,
    no_fmt: bool,
    schema: &HostSchema,
) -> Result<Option<PathBuf>, ()> {
    let (label, source) = read_input_source(input)?;
    let parsed = kratu::parse(&source);
    let mut warnings: Vec<kratu::Diagnostic> = if parsed.diagnostics.is_empty() {
        Vec::new()
    } else {
        parsed
            .diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .cloned()
            .collect()
    };

    let mir = match kratu::sema::analyze_with_warnings(&parsed, schema) {
        Ok((mir, sema_warnings)) => {
            if !sema_warnings.is_empty() {
                warnings.extend(sema_warnings);
            }
            mir
        }
        Err(diagnostics) => {
            for diag in &diagnostics {
                eprint!("{}", diag.render(&label, &source));
            }
            return Err(());
        }
    };

    if !warnings.is_empty() && !quiet {
        for warn in &warnings {
            eprint!("{}", warn.render(&label, &source));
        }
    }

    // `--check` discards generated source, and `--out-dir` batches one `rustfmt` call after all
    // files are written, so skip per-file `rustfmt` subprocesses in both modes.
    let generated = if check || no_fmt || out_dir.is_some() {
        kratu::transpile::transpile_rust_unformatted(&mir)
    } else {
        kratu::transpile_rust(&mir)
    }
    .map_err(|err| {
        eprintln!("error: `{label}`: {err}");
    })?;

    if deny_warnings && !warnings.is_empty() {
        eprintln!(
            "error: `{label}`: aborting due to {} warning(s) (`--deny-warnings`)",
            warnings.len()
        );
        return Err(());
    }

    if check {
        return Ok(None);
    }

    if let Some(out_path) = output {
        write_output_file(out_path, &generated)?;
        Ok(None)
    } else if let Some(dir) = out_dir {
        let out_path = match input {
            InputSource::File(in_path) => match in_path.file_stem().and_then(|s| s.to_str()) {
                Some(stem) if !stem.is_empty() => dir.join(format!("{stem}.rs")),
                _ => {
                    eprintln!(
                        "error: cannot derive UTF-8 file stem for `{}`",
                        in_path.display()
                    );
                    return Err(());
                }
            },
            InputSource::Stdin => dir.join("stdin.rs"),
        };
        write_output_file(&out_path, &generated)?;
        Ok(Some(out_path))
    } else {
        let mut stdout = io::stdout().lock();
        if let Err(err) = stdout.write_all(generated.as_bytes()) {
            eprintln!("error: failed to write generated Rust to stdout: {err}");
            return Err(());
        }
        Ok(None)
    }
}

/// Formats a batch of generated `.rs` files in a single `rustfmt` subprocess, falling back
/// cleanly to the already-written unformatted files if `rustfmt` is unavailable or fails.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn format_rust_batch(paths: &[PathBuf]) {
    let _ = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .args(paths)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn write_output_file(path: &Path, content: &str) -> Result<(), ()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!(
            "error: failed to create directory `{}`: {err}",
            parent.display()
        );
        return Err(());
    }
    if let Err(err) = fs::write(path, content) {
        eprintln!("error: failed to write `{}`: {err}", path.display());
        return Err(());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WORKFLOW_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct WorkflowTempDir {
        path: PathBuf,
    }

    impl WorkflowTempDir {
        fn new(tag: &str) -> Self {
            let id = WORKFLOW_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kalpa_cli_workflow_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn s(&self, rel: &str) -> String {
            self.path.join(rel).to_string_lossy().into_owned()
        }
    }

    impl Drop for WorkflowTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    const CLEAN_SCRIPT: &str = "\
module test::clean;

tag Marker;

sys setup {
    spawn { Marker };
}

schedule Startup {
    setup,
}
";

    const UNFORMATTED_SCRIPT: &str = "module   test::clean ;\n\ntag   Marker ;\n\nsys  setup{spawn{Marker};}\n\nschedule Startup{setup,}\n";

    const WARN_SCRIPT: &str = "\
module test::warn_demo;

component UnusedComp {
    val: f32 = 0.0,
}

sys empty_sys {
}

schedule Startup {
    empty_sys,
}
";

    const SYNTAX_BROKEN_SCRIPT: &str = "module test::broken;\nsys {\n";

    #[test]
    fn collect_kratu_files_recurses_and_skips_target_and_git() {
        let tmp = WorkflowTempDir::new("collect");
        fs::create_dir_all(tmp.path().join("sub/nested")).expect("mkdir");
        fs::create_dir_all(tmp.path().join("target/debug")).expect("mkdir target");
        fs::create_dir_all(tmp.path().join(".git/objects")).expect("mkdir .git");

        fs::write(tmp.path().join("a.kratu"), CLEAN_SCRIPT).expect("write a");
        fs::write(tmp.path().join("sub/nested/b.kratu"), CLEAN_SCRIPT).expect("write b");
        fs::write(tmp.path().join("ignore.txt"), "text").expect("write txt");
        fs::write(tmp.path().join("target/debug/skip.kratu"), CLEAN_SCRIPT).expect("write target");
        fs::write(tmp.path().join(".git/objects/skip.kratu"), CLEAN_SCRIPT).expect("write git");

        let mut found = Vec::new();
        collect_kratu_files(tmp.path(), &mut found).expect("collect");
        found.sort();
        assert_eq!(found.len(), 2);
        assert!(found[0].ends_with("a.kratu"));
        assert!(found[1].ends_with("b.kratu"));

        let mut missing = Vec::new();
        assert_eq!(
            collect_kratu_files(&tmp.path().join("does_not_exist"), &mut missing),
            Err(1)
        );
    }

    #[test]
    fn render_unified_diff_formats_modifications_additions_and_removals() {
        let diff = render_unified_diff("demo.kratu", "a\nb\nc\n", "a\nB\n");
        assert!(diff.contains("--- demo.kratu\n"));
        assert!(diff.contains("+++ demo.kratu (formatted)\n"));
        assert!(diff.contains(" a\n-b\n+B\n-c\n"));

        let added = render_unified_diff("demo.kratu", "a\n", "a\nb\n");
        assert!(added.contains(" a\n+b\n"));
    }

    #[test]
    fn apply_lint_override_handles_codes_names_and_errors() {
        let mut cfg = LintConfig::default();
        apply_lint_override(&mut cfg, "W0202", LintLevel::Allow).expect("allow by code");
        apply_lint_override(&mut cfg, "unused_declaration", LintLevel::Warn).expect("warn by name");
        apply_lint_override(&mut cfg, "W0203", LintLevel::Deny).expect("deny by code");
        assert!(apply_lint_override(&mut cfg, "", LintLevel::Allow).is_err());
        assert!(apply_lint_override(&mut cfg, "W9999", LintLevel::Deny).is_err());
    }

    #[test]
    fn cmd_fmt_covers_check_in_place_stdout_diff_recursion_and_errors() {
        assert_eq!(cmd_fmt(vec!["--help".into()]), Ok(()));
        assert_eq!(cmd_fmt(vec!["--bogus".into()]), Err(2));
        assert_eq!(cmd_fmt(vec!["--check".into(), "--diff".into()]), Err(2));

        let tmp = WorkflowTempDir::new("fmt");
        let empty_dir = tmp.path().join("empty");
        fs::create_dir_all(&empty_dir).expect("mkdir empty");
        assert_eq!(
            cmd_fmt(vec![empty_dir.to_string_lossy().into_owned()]),
            Err(1)
        );
        assert_eq!(cmd_fmt(vec![tmp.s("missing.kratu")]), Err(1));

        let nested = tmp.path().join("scripts/sub");
        fs::create_dir_all(&nested).expect("mkdir scripts");
        let file_a = tmp.path().join("scripts/a.kratu");
        let file_b = nested.join("b.kratu");
        let dashed = tmp.path().join("scripts/-dash.kratu");
        fs::write(&file_a, UNFORMATTED_SCRIPT).expect("write a");
        fs::write(&file_b, UNFORMATTED_SCRIPT).expect("write b");
        fs::write(&dashed, UNFORMATTED_SCRIPT).expect("write dash");

        // `--check` fails before formatting
        assert_eq!(cmd_fmt(vec!["--check".into(), tmp.s("scripts")]), Err(1));
        // `--diff` fails with exit 1 when changes exist
        assert_eq!(
            cmd_fmt(vec!["--diff".into(), tmp.s("scripts/a.kratu")]),
            Err(1)
        );
        // `--stdout` succeeds without modifying the file
        assert_eq!(
            cmd_fmt(vec!["--stdout".into(), tmp.s("scripts/a.kratu")]),
            Ok(())
        );
        assert_eq!(
            fs::read_to_string(&file_a).expect("read a"),
            UNFORMATTED_SCRIPT
        );

        // In-place directory recursion formats all nested scripts
        assert_eq!(cmd_fmt(vec![tmp.s("scripts")]), Ok(()));
        // `--check` now passes
        assert_eq!(cmd_fmt(vec!["--check".into(), tmp.s("scripts")]), Ok(()));
        // `--diff` now returns Ok(())
        assert_eq!(cmd_fmt(vec!["--diff".into(), tmp.s("scripts")]), Ok(()));

        // `--` separator allows dash-prefixed path
        fs::write(&dashed, UNFORMATTED_SCRIPT).expect("re-dirty dash");
        assert_eq!(
            cmd_fmt(vec!["--".into(), dashed.to_string_lossy().into_owned()]),
            Ok(())
        );
        assert_eq!(
            cmd_fmt(vec![
                "--check".into(),
                "--".into(),
                dashed.to_string_lossy().into_owned()
            ]),
            Ok(())
        );

        // Syntax error fails with Err(1)
        let broken = tmp.path().join("broken.kratu");
        fs::write(&broken, SYNTAX_BROKEN_SCRIPT).expect("write broken");
        assert_eq!(cmd_fmt(vec![broken.to_string_lossy().into_owned()]), Err(1));
    }

    #[test]
    fn cmd_lint_covers_clean_warnings_overrides_and_errors() {
        assert_eq!(cmd_lint(vec!["--help".into()]), Ok(()));
        assert_eq!(cmd_lint(vec!["--list-lints".into()]), Ok(()));
        assert_eq!(cmd_lint(vec!["--bogus".into()]), Err(2));
        for flag in ["-D", "--allow", "--warn", "--deny"] {
            assert_eq!(cmd_lint(vec![flag.into()]), Err(2));
        }
        assert_eq!(cmd_lint(vec!["--allow=".into()]), Err(2));
        assert_eq!(cmd_lint(vec!["--warn=W9999".into()]), Err(2));
        assert_eq!(cmd_lint(vec!["--deny=unknown_rule".into()]), Err(2));
        assert_eq!(cmd_lint(vec!["-D".into(), "unknown_rule".into()]), Err(2));

        let tmp = WorkflowTempDir::new("lint");
        let clean = tmp.path().join("clean.kratu");
        let warn = tmp.path().join("warn.kratu");
        let broken = tmp.path().join("broken.kratu");
        fs::write(&clean, CLEAN_SCRIPT).expect("write clean");
        fs::write(&warn, WARN_SCRIPT).expect("write warn");
        fs::write(&broken, SYNTAX_BROKEN_SCRIPT).expect("write broken");

        assert_eq!(cmd_lint(vec![clean.to_string_lossy().into_owned()]), Ok(()));
        assert_eq!(
            cmd_lint(vec![
                "--no-std-schema".into(),
                clean.to_string_lossy().into_owned()
            ]),
            Ok(())
        );

        // Warning script passes without --deny-warnings, fails with --deny-warnings or -D warnings
        assert_eq!(
            cmd_lint(vec!["--quiet".into(), warn.to_string_lossy().into_owned()]),
            Ok(())
        );
        assert_eq!(
            cmd_lint(vec![
                "--deny-warnings".into(),
                "--quiet".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Err(1)
        );
        assert_eq!(
            cmd_lint(vec![
                "-D".into(),
                "warnings".into(),
                "-q".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Err(1)
        );

        // Individual rule overrides
        assert_eq!(
            cmd_lint(vec![
                "-D".into(),
                "W0202".into(),
                "-q".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Err(1)
        );
        assert_eq!(
            cmd_lint(vec![
                "--deny=W0202".into(),
                "-q".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Err(1)
        );
        assert_eq!(
            cmd_lint(vec![
                "--allow".into(),
                "W0202".into(),
                "--allow=W0102".into(),
                "--warn=W0203".into(),
                "--deny-warnings".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Ok(())
        );

        // Syntax error fails with Err(1)
        assert_eq!(
            cmd_lint(vec![broken.to_string_lossy().into_owned()]),
            Err(1)
        );
    }

    #[test]
    fn cmd_transpile_covers_check_outputs_flags_and_errors() {
        assert_eq!(cmd_transpile(vec!["--help".into()]), Ok(()));
        assert_eq!(cmd_transpile(vec!["--bogus".into()]), Err(2));
        assert_eq!(cmd_transpile(vec!["-o".into()]), Err(2));
        assert_eq!(cmd_transpile(vec!["--output=".into()]), Err(2));
        assert_eq!(cmd_transpile(vec!["--out-dir".into()]), Err(2));
        assert_eq!(cmd_transpile(vec!["--out-dir=".into()]), Err(2));
        assert_eq!(
            cmd_transpile(vec![
                "-o".into(),
                "a.rs".into(),
                "--out-dir".into(),
                "out".into(),
                "in.kratu".into(),
            ]),
            Err(2)
        );
        assert_eq!(
            cmd_transpile(vec![
                "-o".into(),
                "a.rs".into(),
                "one.kratu".into(),
                "two.kratu".into(),
            ]),
            Err(2)
        );

        let tmp = WorkflowTempDir::new("transpile");
        let scripts_dir = tmp.path().join("scripts");
        let empty_dir = tmp.path().join("empty");
        fs::create_dir_all(&scripts_dir).expect("mkdir scripts");
        fs::create_dir_all(&empty_dir).expect("mkdir empty");

        let clean = scripts_dir.join("clean.kratu");
        let warn = tmp.path().join("warn.kratu");
        let broken = tmp.path().join("broken.kratu");
        fs::write(&clean, CLEAN_SCRIPT).expect("write clean");
        fs::write(&warn, WARN_SCRIPT).expect("write warn");
        fs::write(&broken, SYNTAX_BROKEN_SCRIPT).expect("write broken");

        // Missing file & empty directory errors
        assert_eq!(cmd_transpile(vec![tmp.s("missing.kratu")]), Err(1));
        assert_eq!(
            cmd_transpile(vec![
                "--check".into(),
                empty_dir.to_string_lossy().into_owned()
            ]),
            Err(1)
        );

        // Directory without --out-dir or --check, and directory with -o
        assert_eq!(
            cmd_transpile(vec![scripts_dir.to_string_lossy().into_owned()]),
            Err(2)
        );
        assert_eq!(
            cmd_transpile(vec![
                "-o".into(),
                tmp.s("out.rs"),
                scripts_dir.to_string_lossy().into_owned()
            ]),
            Err(2)
        );

        // `--check`, `--no-std-schema`, `-o` / `--output=`, `--out-dir` / `--out-dir=`, `--no-fmt`
        assert_eq!(
            cmd_transpile(vec![
                "--check".into(),
                "--no-std-schema".into(),
                clean.to_string_lossy().into_owned()
            ]),
            Ok(())
        );

        let single_out = tmp.path().join("nested_out/single.rs");
        assert_eq!(
            cmd_transpile(vec![
                "-o".into(),
                single_out.to_string_lossy().into_owned(),
                clean.to_string_lossy().into_owned()
            ]),
            Ok(())
        );
        let generated = fs::read_to_string(&single_out).expect("read single.rs");
        assert!(generated.contains("#![forbid(unsafe_code)]"));
        assert!(generated.contains("Marker"));

        let unformatted_out = tmp.path().join("unfmt.rs");
        assert_eq!(
            cmd_transpile(vec![
                format!("--output={}", unformatted_out.display()),
                "--no-fmt".into(),
                clean.to_string_lossy().into_owned()
            ]),
            Ok(())
        );
        assert!(
            fs::read_to_string(&unformatted_out)
                .expect("read unfmt.rs")
                .contains("#![forbid(unsafe_code)]")
        );

        let dir_out = tmp.path().join("gen_dir");
        assert_eq!(
            cmd_transpile(vec![
                format!("--out-dir={}", dir_out.display()),
                scripts_dir.to_string_lossy().into_owned()
            ]),
            Ok(())
        );
        assert!(dir_out.join("clean.rs").is_file());

        // Warnings & --deny-warnings
        assert_eq!(
            cmd_transpile(vec![
                "--check".into(),
                "--quiet".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Ok(())
        );
        assert_eq!(
            cmd_transpile(vec![
                "--check".into(),
                "--deny-warnings".into(),
                "-q".into(),
                warn.to_string_lossy().into_owned()
            ]),
            Err(1)
        );

        // Syntax error fails with Err(1)
        assert_eq!(
            cmd_transpile(vec![
                "--check".into(),
                broken.to_string_lossy().into_owned()
            ]),
            Err(1)
        );
    }

    #[test]
    fn cmd_run_validates_flags_and_missing_manifests_without_building() {
        assert_eq!(cmd_run(vec!["--help".into()]), Ok(()));
        assert_eq!(cmd_run(vec!["--bogus".into()]), Err(2));
        assert_eq!(cmd_run(vec!["unexpected".into()]), Err(2));
        assert_eq!(cmd_run(vec!["--manifest-path".into()]), Err(2));
        assert_eq!(cmd_run(vec!["--manifest-path=".into()]), Err(2));

        let tmp = WorkflowTempDir::new("run");
        assert_eq!(
            cmd_run(vec![
                "--manifest-path".into(),
                tmp.s("nonexistent/Cargo.toml")
            ]),
            Err(1)
        );
        assert_eq!(
            cmd_run(vec![format!(
                "--manifest-path={}",
                tmp.s("missing/Cargo.toml")
            )]),
            Err(1)
        );
    }
}
