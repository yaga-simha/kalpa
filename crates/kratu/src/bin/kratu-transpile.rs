#![forbid(unsafe_code)]
//! Standalone CLI binary (`kratu-transpile`) for compiling `.kratu` scripts into
//! standalone, `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust code.
//!
//! # Intent
//! Provide a zero-Bevy, zero-extra-dependency command-line tool that parses, semantically
//! analyzes, optimizes, and transpiles `.kratu` ECS scripts into idiomatic native Bevy Rust
//! files—either to stdout, to a single output file, or in batch mode to an output directory.
//!
//! # Exit Codes
//! - `0`: All inputs transpiled (or checked) cleanly.
//! - `1`: Compilation, transpilation, `--deny-warnings`, or I/O error.
//! - `2`: CLI usage / argument error.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use kratu::{HostSchema, Severity};

/// Usage text printed for `-h` / `--help`.
const HELP_TEXT: &str = "\
kratu-transpile - Transpile Kratu (.kratu) ECS scripts into standalone Bevy 0.20.1 Rust

USAGE:
    kratu-transpile [OPTIONS] <INPUT>...

ARGS:
    <INPUT>...    One or more .kratu files, `-` for stdin, or directories (with --out-dir/--check)

OPTIONS:
    -o, --output <PATH>    Write generated Rust to <PATH> (creates parent directories; single input only)
        --out-dir <DIR>    Transpile inputs (and *.kratu in directories) to <DIR>/<stem>.rs
        --check            Parse, analyze, and transpile without writing any output
        --deny-warnings    Treat parse and semantic warnings as fatal errors (exit 1)
    -q, --quiet            Suppress warning output on stderr (errors are still printed)
        --manifest <PATH>  Load HostSchema from a schema_manifest.json file (default: auto-discover .kalpa/schema_manifest.json)
        --no-std-schema    Use empty HostSchema::default() instead of discovered/standard HostSchema
        --no-fmt           Skip running rustfmt on generated Rust output
    -h, --help             Print this help message and exit
    -V, --version          Print version information and exit

EXIT CODES:
    0    Success
    1    Parse, semantic, transpilation, --deny-warnings, or I/O error
    2    CLI usage error

EXAMPLES:
    kratu-transpile examples/sandbox/tests/fixtures/arena.kratu
    kratu-transpile examples/sandbox/tests/fixtures/arena.kratu -o src/generated/arena.rs
    kratu-transpile --out-dir src/generated examples/sandbox/assets/scripts/
    kratu-transpile --check --deny-warnings examples/sandbox/assets/scripts/features/
    cat script.kratu | kratu-transpile -
";

/// Parsed command-line options for `kratu-transpile`.
struct CliArgs {
    inputs: Vec<String>,
    output: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    manifest: Option<PathBuf>,
    check: bool,
    deny_warnings: bool,
    quiet: bool,
    no_std_schema: bool,
    no_fmt: bool,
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
    File {
        path: PathBuf,
        rel_path: Option<PathBuf>,
    },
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
                "kratu-transpile {}",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
        ParseOutcome::UsageError(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run `kratu-transpile --help` for usage information.");
            return Err(2);
        }
        ParseOutcome::Run(cli) => cli,
    };

    let resolved = resolve_inputs(&args)?;

    if !args.check
        && let Some(out_dir) = &args.out_dir
        && let Err(err) = fs::create_dir_all(out_dir)
    {
        eprintln!(
            "error: failed to create output directory `{}`: {err}",
            out_dir.display()
        );
        return Err(1);
    }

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
                InputSource::File { path, .. } => Some(path.as_path()),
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

    let out_paths = match compute_out_paths(&resolved, args.out_dir.as_deref()) {
        Ok(paths) => paths,
        Err(()) => return Err(1),
    };

    let mut had_error = false;

    for (source_kind, out_dir_path) in resolved.iter().zip(out_paths.iter()) {
        if let Err(()) = process_input(source_kind, out_dir_path.as_deref(), &args, &schema) {
            had_error = true;
        }
    }

    if had_error { Err(1) } else { Ok(()) }
}

/// Parses CLI arguments cleanly using only `std` (zero external argument-parsing crates).
fn parse_args<I>(iter: I) -> ParseOutcome
where
    I: IntoIterator<Item = String>,
{
    let mut args = iter.into_iter();
    let mut inputs = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut check = false;
    let mut deny_warnings = false;
    let mut quiet = false;
    let mut no_std_schema = false;
    let mut no_fmt = false;
    let mut positional_only = false;

    while let Some(arg) = args.next() {
        if positional_only {
            inputs.push(arg);
            continue;
        }

        match arg.as_str() {
            "--" => {
                positional_only = true;
            }
            "-h" | "--help" => return ParseOutcome::Help,
            "-V" | "--version" => return ParseOutcome::Version,
            "--check" => check = true,
            "--deny-warnings" => deny_warnings = true,
            "-q" | "--quiet" => quiet = true,
            "--no-std-schema" => no_std_schema = true,
            "--no-fmt" => no_fmt = true,
            "--manifest" => match args.next() {
                Some(val) if !val.is_empty() => manifest = Some(PathBuf::from(val)),
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--manifest` requires a <PATH>".to_string(),
                    );
                }
            },
            "-o" | "--output" => match args.next() {
                Some(val) if !val.is_empty() => output = Some(PathBuf::from(val)),
                _ => {
                    return ParseOutcome::UsageError(format!("option `{arg}` requires a <PATH>"));
                }
            },
            "--out-dir" => match args.next() {
                Some(val) if !val.is_empty() => out_dir = Some(PathBuf::from(val)),
                _ => {
                    return ParseOutcome::UsageError(
                        "option `--out-dir` requires a <DIR>".to_string(),
                    );
                }
            },
            "-" => inputs.push(arg),
            other if other.starts_with("--manifest=") => {
                let val = &other["--manifest=".len()..];
                if val.is_empty() {
                    return ParseOutcome::UsageError(
                        "option `--manifest=` requires a non-empty <PATH>".to_string(),
                    );
                }
                manifest = Some(PathBuf::from(val));
            }
            other if other.starts_with("--output=") => {
                let val = &other["--output=".len()..];
                if val.is_empty() {
                    return ParseOutcome::UsageError(
                        "option `--output=` requires a non-empty <PATH>".to_string(),
                    );
                }
                output = Some(PathBuf::from(val));
            }
            other if other.starts_with("--out-dir=") => {
                let val = &other["--out-dir=".len()..];
                if val.is_empty() {
                    return ParseOutcome::UsageError(
                        "option `--out-dir=` requires a non-empty <DIR>".to_string(),
                    );
                }
                out_dir = Some(PathBuf::from(val));
            }
            other if other.starts_with('-') => {
                return ParseOutcome::UsageError(format!("unknown option `{other}`"));
            }
            _ => inputs.push(arg),
        }
    }

    if inputs.is_empty() {
        return ParseOutcome::UsageError("missing required <INPUT> argument".to_string());
    }
    if no_std_schema && manifest.is_some() {
        return ParseOutcome::UsageError(
            "cannot combine `--no-std-schema` with `--manifest`".into(),
        );
    }
    if output.is_some() && out_dir.is_some() {
        return ParseOutcome::UsageError("cannot combine `-o`/`--output` with `--out-dir`".into());
    }
    if output.is_some() && inputs.len() > 1 {
        return ParseOutcome::UsageError(
            "cannot combine `-o`/`--output` with multiple inputs; use `--out-dir` instead".into(),
        );
    }
    if out_dir.is_some() && inputs.iter().any(|i| i == "-") {
        return ParseOutcome::UsageError("cannot use stdin (`-`) with `--out-dir`".into());
    }
    if inputs.len() > 1 && out_dir.is_none() && !check {
        return ParseOutcome::UsageError(
            "multiple inputs require `--out-dir <DIR>` or `--check`".into(),
        );
    }

    ParseOutcome::Run(CliArgs {
        inputs,
        output,
        out_dir,
        manifest,
        check,
        deny_warnings,
        quiet,
        no_std_schema,
        no_fmt,
    })
}

/// Validates and expands input arguments (including directory traversal for `*.kratu` files).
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
            if args.output.is_some() {
                eprintln!(
                    "error: cannot use `-o`/`--output` with directory input `{}`; use `--out-dir`",
                    path.display()
                );
                return Err(2);
            }
            if args.out_dir.is_none() && !args.check {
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
            for file in found {
                let rel_path = file.strip_prefix(&path).ok().map(Path::to_path_buf);
                resolved.push(InputSource::File {
                    path: file,
                    rel_path,
                });
            }
        } else {
            resolved.push(InputSource::File {
                path,
                rel_path: None,
            });
        }
    }

    Ok(resolved)
}

/// Computes per-input `--out-dir` targets: unique file stems stay flat (`<dir>/<stem>.rs`),
/// while colliding stems preserve their relative directory subpaths so files never overwrite.
fn compute_out_paths(
    resolved: &[InputSource],
    out_dir: Option<&Path>,
) -> Result<Vec<Option<PathBuf>>, ()> {
    let Some(out_dir) = out_dir else {
        return Ok(vec![None; resolved.len()]);
    };
    let mut stem_counts: HashMap<String, usize> = HashMap::new();
    for src in resolved {
        if let InputSource::File { path, .. } = src {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                eprintln!(
                    "error: cannot derive UTF-8 file stem for `{}`",
                    path.display()
                );
                return Err(());
            };
            if stem.is_empty() {
                eprintln!(
                    "error: cannot derive UTF-8 file stem for `{}`",
                    path.display()
                );
                return Err(());
            }
            *stem_counts.entry(stem.to_owned()).or_insert(0) += 1;
        }
    }

    let mut used = HashSet::new();
    let mut out = Vec::with_capacity(resolved.len());
    for (idx, src) in resolved.iter().enumerate() {
        let InputSource::File { path, rel_path } = src else {
            eprintln!("error: cannot write stdin to `--out-dir`");
            return Err(());
        };
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module");
        let mut cand = if stem_counts.get(stem).copied().unwrap_or(0) <= 1 {
            out_dir.join(format!("{stem}.rs"))
        } else if let Some(rel) = rel_path {
            out_dir.join(rel.with_extension("rs"))
        } else {
            let clean_rel: PathBuf = path
                .components()
                .filter_map(|c| match c {
                    Component::Normal(s) => Some(s),
                    _ => None,
                })
                .collect();
            out_dir.join(clean_rel.with_extension("rs"))
        };
        if !used.insert(cand.clone()) {
            let parent = cand.parent().unwrap_or(out_dir);
            cand = parent.join(format!("{stem}_{}.rs", idx + 1));
            used.insert(cand.clone());
        }
        out.push(Some(cand));
    }
    Ok(out)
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

/// Reads, parses, analyzes, transpiles, and emits output for a single input source.
fn process_input(
    input: &InputSource,
    out_dir_path: Option<&Path>,
    args: &CliArgs,
    schema: &HostSchema,
) -> Result<(), ()> {
    let (label, source) = match input {
        InputSource::Stdin => {
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("error: failed to read stdin: {err}");
                return Err(());
            }
            ("<stdin>".to_string(), buf)
        }
        InputSource::File { path, .. } => match fs::read_to_string(path) {
            Ok(content) => (path.display().to_string(), content),
            Err(err) => {
                eprintln!("error: failed to read `{}`: {err}", path.display());
                return Err(());
            }
        },
    };

    let parsed = kratu::parse(&source);
    let mut warnings: Vec<kratu::Diagnostic> = parsed
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .cloned()
        .collect();

    let mir = match kratu::sema::analyze_with_warnings(&parsed, schema) {
        Ok((mir, sema_warnings)) => {
            warnings.extend(sema_warnings);
            mir
        }
        Err(diagnostics) => {
            for diag in &diagnostics {
                eprint!("{}", diag.render(&label, &source));
            }
            return Err(());
        }
    };

    if !warnings.is_empty() && !args.quiet {
        for warn in &warnings {
            eprint!("{}", warn.render(&label, &source));
        }
    }

    let res = if args.no_fmt || args.check {
        kratu::transpile::transpile_rust_unformatted(&mir)
    } else {
        kratu::transpile_rust(&mir)
    };
    let generated = match res {
        Ok(rust_code) => rust_code,
        Err(err) => {
            eprintln!("error: `{label}`: {err}");
            return Err(());
        }
    };

    if args.deny_warnings && !warnings.is_empty() {
        eprintln!(
            "error: `{label}`: aborting due to {} warning(s) (`--deny-warnings`)",
            warnings.len()
        );
        return Err(());
    }

    if args.check {
        return Ok(());
    }

    if let Some(out_path) = &args.output {
        write_output_file(out_path, &generated)?;
    } else if let Some(out_path) = out_dir_path {
        write_output_file(out_path, &generated)?;
    } else {
        let mut stdout = io::stdout().lock();
        if let Err(err) = stdout.write_all(generated.as_bytes()) {
            eprintln!("error: failed to write to stdout: {err}");
            return Err(());
        }
    }

    Ok(())
}

/// Writes generated Rust code to `path`, creating parent directories when needed.
fn write_output_file(path: &Path, contents: &str) -> Result<(), ()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!(
            "error: failed to create parent directory `{}`: {err}",
            parent.display()
        );
        return Err(());
    }

    if let Err(err) = fs::write(path, contents) {
        eprintln!("error: failed to write `{}`: {err}", path.display());
        return Err(());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_out_paths_keeps_unique_flat_and_disambiguates_collisions() {
        let resolved = vec![
            InputSource::File {
                path: PathBuf::from("dir/alpha.kratu"),
                rel_path: Some(PathBuf::from("alpha.kratu")),
            },
            InputSource::File {
                path: PathBuf::from("dir/nested/beta.kratu"),
                rel_path: Some(PathBuf::from("nested/beta.kratu")),
            },
            InputSource::File {
                path: PathBuf::from("dir/a/foo.kratu"),
                rel_path: Some(PathBuf::from("a/foo.kratu")),
            },
            InputSource::File {
                path: PathBuf::from("dir/b/foo.kratu"),
                rel_path: Some(PathBuf::from("b/foo.kratu")),
            },
        ];
        let out_dir = Path::new("out");
        let paths = compute_out_paths(&resolved, Some(out_dir)).expect("out paths");
        assert_eq!(
            paths,
            vec![
                Some(PathBuf::from("out/alpha.rs")),
                Some(PathBuf::from("out/beta.rs")),
                Some(PathBuf::from("out/a/foo.rs")),
                Some(PathBuf::from("out/b/foo.rs")),
            ]
        );
    }
}
