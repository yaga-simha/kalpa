#![forbid(unsafe_code)]
//! Standalone CLI binary (`kratu-fmt`) for formatting Kratu (`.kratu`) scripts.
//!
//! # Intent
//! Provide a zero-Bevy, zero-extra-dependency Rustfmt-style command-line formatter for `.kratu`
//! files, directories, and stdin (`-`) with `--check`, `--stdout`, and `--diff` modes.
//!
//! # Exit Codes
//! - `0`: All inputs formatted (or already formatted in `--check`/`--diff` mode).
//! - `1`: Unformatted input detected (`--check`/`--diff`), parse error, or I/O error.
//! - `2`: CLI usage / argument error.

use std::env;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Usage text printed for `-h` / `--help`.
const HELP_TEXT: &str = "\
kratu-fmt - Rustfmt-style formatter for Kratu (.kratu) ECS scripts

USAGE:
    kratu-fmt [OPTIONS] <INPUT>...

ARGS:
    <INPUT>...    One or more .kratu files, `-` for stdin, or directories (scanned recursively for *.kratu)

OPTIONS:
        --check       Exit 0 if all inputs are formatted, 1 if any would change (prints unformatted paths)
        --stdout      Print formatted output to stdout without modifying files
        --diff        Print a unified-style line diff to stdout without modifying files (exits 1 if changes)
    -h, --help        Print this help message and exit
    -V, --version     Print version information and exit

EXIT CODES:
    0    Success (or all inputs already formatted)
    1    Needs formatting (--check/--diff), parse error, or I/O error
    2    CLI usage error

EXAMPLES:
    kratu-fmt examples/sandbox/assets/scripts/features/01_ecs_queries.kratu
    kratu-fmt --check examples/sandbox/assets/scripts/
    kratu-fmt --diff examples/sandbox/assets/scripts/features/01_ecs_queries.kratu
    cat script.kratu | kratu-fmt -
";

/// Output mode selected via CLI flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    /// Format files in place (and stdin `-` to stdout).
    InPlace,
    /// Check whether inputs are already formatted without modifying files.
    Check,
    /// Print formatted output to stdout without modifying files.
    Stdout,
    /// Print unified-style diff to stdout without modifying files.
    Diff,
}

/// Parsed command-line options for `kratu-fmt`.
struct CliArgs {
    inputs: Vec<String>,
    mode: OutputMode,
}

/// Result of parsing `std::env::args()`.
enum ParseOutcome {
    Run(CliArgs),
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
                "kratu-fmt {}",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
        ParseOutcome::UsageError(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run `kratu-fmt --help` for usage information.");
            return Err(2);
        }
        ParseOutcome::Run(cli) => cli,
    };

    let resolved = resolve_inputs(&args)?;

    let mut had_error = false;
    let mut needs_formatting = false;

    for source_kind in &resolved {
        match process_input(source_kind, args.mode) {
            Ok(changed) => {
                if changed {
                    needs_formatting = true;
                }
            }
            Err(()) => {
                had_error = true;
            }
        }
    }

    if had_error || (matches!(args.mode, OutputMode::Check | OutputMode::Diff) && needs_formatting)
    {
        Err(1)
    } else {
        Ok(())
    }
}

/// Parses CLI arguments cleanly using only `std` (zero external argument-parsing crates).
fn parse_args<I>(iter: I) -> ParseOutcome
where
    I: IntoIterator<Item = String>,
{
    let mut inputs = Vec::new();
    let mut check = false;
    let mut stdout = false;
    let mut diff = false;
    let mut positional_only = false;

    for arg in iter {
        if positional_only {
            inputs.push(arg);
            continue;
        }

        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => return ParseOutcome::Help,
            "-V" | "--version" => return ParseOutcome::Version,
            "--check" => check = true,
            "--stdout" => stdout = true,
            "--diff" => diff = true,
            "-" => inputs.push(arg),
            other if other.starts_with('-') => {
                return ParseOutcome::UsageError(format!("unknown option `{other}`"));
            }
            _ => inputs.push(arg),
        }
    }

    if inputs.is_empty() {
        return ParseOutcome::UsageError("missing required <INPUT> argument".to_string());
    }

    let mode_count = usize::from(check) + usize::from(stdout) + usize::from(diff);
    if mode_count > 1 {
        return ParseOutcome::UsageError(
            "cannot combine `--check`, `--stdout`, and `--diff`".to_string(),
        );
    }

    let mode = if check {
        OutputMode::Check
    } else if stdout {
        OutputMode::Stdout
    } else if diff {
        OutputMode::Diff
    } else {
        OutputMode::InPlace
    };

    ParseOutcome::Run(CliArgs { inputs, mode })
}

/// Validates and expands input arguments (including recursive directory traversal for `*.kratu`).
fn resolve_inputs(args: &CliArgs) -> Result<Vec<InputSource>, u8> {
    let mut resolved = Vec::new();

    for raw in &args.inputs {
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

/// Reads, formats, and handles output for a single input source.
/// Returns `Ok(changed)` where `changed` is `true` if formatting modified the input.
fn process_input(input: &InputSource, mode: OutputMode) -> Result<bool, ()> {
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
        OutputMode::Check => {
            if changed {
                let mut stdout = io::stdout().lock();
                if let Err(err) = writeln!(stdout, "{label}") {
                    eprintln!("error: failed to write to stdout: {err}");
                    return Err(());
                }
            }
        }
        OutputMode::Stdout => {
            let mut stdout = io::stdout().lock();
            if let Err(err) = stdout.write_all(formatted.as_bytes()) {
                eprintln!("error: failed to write to stdout: {err}");
                return Err(());
            }
        }
        OutputMode::Diff => {
            if changed {
                let diff_text = render_unified_diff(&label, &source, &formatted);
                let mut stdout = io::stdout().lock();
                if let Err(err) = stdout.write_all(diff_text.as_bytes()) {
                    eprintln!("error: failed to write to stdout: {err}");
                    return Err(());
                }
            }
        }
        OutputMode::InPlace => match input {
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

/// Renders a simple unified-style line diff between `original` and `formatted`.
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
