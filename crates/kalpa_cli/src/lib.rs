#![forbid(unsafe_code)]
//! Bootstrap and developer workflow CLI library for Kalpa + Kratu Bevy `0.20.1` projects.
//!
//! # Intent
//! Provide a zero-Bevy, zero-extra-dependency CLI (`kalpa`) that scaffolds standalone
//! Kalpa + Kratu Bevy `0.20.1` projects (`new`, `init`), launches live-reloading apps (`run`),
//! formats/lints/transpiles `.kratu` scripts (`fmt`, `lint`, `transpile`), and checks toolchain
//! prerequisites (`doctor`).

pub mod doctor;
pub mod scaffold;
pub mod templates;
pub mod workflow;

use std::env;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use scaffold::{
    KalpaDepSource, ScaffoldOptions, TemplateKind, detect_kalpa_workspace_root,
    infer_package_name_from_dir, scaffold_project,
};

const TOP_HELP: &str = "\
kalpa - Bootstrap and developer workflow CLI for Kalpa + Kratu (Bevy 0.20.1)

USAGE:
    kalpa <COMMAND> [OPTIONS]

COMMANDS:
    new          Create a new Kalpa + Kratu Bevy 0.20.1 project in a new directory
    init         Initialize a Kalpa + Kratu project in an existing directory
    run          Run the current project with Cargo (`kratu-jit` enabled by default)
    fmt          Format `.kratu` scripts
    lint         Lint `.kratu` scripts with Clippy-style static checks
    transpile    Transpile `.kratu` scripts into standalone Bevy 0.20.1 Rust
    doctor       Check Rust toolchain, Kratu tools, Kalpa workspace, and local scripts
    help         Print this help message or help for a subcommand

OPTIONS:
    -h, --help       Print help information
    -V, --version    Print version information

EXAMPLES:
    kalpa new my-game
    kalpa new my-hud-game --template hud
    kalpa init --template headless
    kalpa run --dylib
    kalpa fmt --check && kalpa lint --deny-warnings
    kalpa transpile --out-dir src/generated
    kalpa doctor
";

const NEW_HELP: &str = "\
kalpa new - Create a new Kalpa + Kratu Bevy 0.20.1 project

USAGE:
    kalpa new <NAME> [DIR] [OPTIONS]

ARGS:
    <NAME>    Cargo package name (e.g. `my-game`)
    [DIR]     Destination directory (defaults to `./<NAME>`)

OPTIONS:
    -t, --template <TEMPLATE>    Template: `3d` (default), `hud`, or `headless`
        --kalpa-path <DIR>       Use local Kalpa workspace path (auto-detected by default)
        --kalpa-git <URL>        Depend on Kalpa crates via git URL instead of local path
        --branch <BRANCH>        Git branch (with --kalpa-git)
        --rev <REV>              Git commit SHA (with --kalpa-git)
        --tag <TAG>              Git tag (with --kalpa-git)
        --no-git                 Skip `git init`
        --force                  Allow writing into an existing non-empty directory
    -h, --help                   Print this help message and exit
";

const INIT_HELP: &str = "\
kalpa init - Initialize a Kalpa + Kratu project in an existing directory

USAGE:
    kalpa init [DIR] [OPTIONS]

ARGS:
    [DIR]    Target directory (defaults to `.`)

OPTIONS:
        --name <NAME>            Cargo package name (defaults to directory name)
    -t, --template <TEMPLATE>    Template: `3d` (default), `hud`, or `headless`
        --kalpa-path <DIR>       Use local Kalpa workspace path (auto-detected by default)
        --kalpa-git <URL>        Depend on Kalpa crates via git URL instead of local path
        --branch <BRANCH>        Git branch (with --kalpa-git)
        --rev <REV>              Git commit SHA (with --kalpa-git)
        --tag <TAG>              Git tag (with --kalpa-git)
        --no-git                 Skip `git init`
        --force                  Overwrite existing project files if present
    -h, --help                   Print this help message and exit
";

/// Entry point executing the `kalpa` CLI from an argument iterator (excluding `argv[0]`).
///
/// Returns `Ok(())` on exit `0` or `Err(exit_code)` (`1` runtime/validation failure, `2` usage error).
pub fn run_cli<I>(args: I) -> Result<(), u8>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let Some(first) = iter.next() else {
        let _ = write!(io::stdout().lock(), "{TOP_HELP}");
        return Ok(());
    };

    let rest: Vec<String> = iter.collect();
    match first.as_str() {
        "-h" | "--help" => {
            let _ = write!(io::stdout().lock(), "{TOP_HELP}");
            Ok(())
        }
        "-V" | "--version" => {
            let _ = writeln!(io::stdout().lock(), "kalpa {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "help" => cmd_help(rest),
        "new" => cmd_new(rest),
        "init" => cmd_init(rest),
        "run" => workflow::cmd_run(rest),
        "fmt" => workflow::cmd_fmt(rest),
        "lint" => workflow::cmd_lint(rest),
        "transpile" => workflow::cmd_transpile(rest),
        "doctor" => doctor::cmd_doctor(rest),
        other if other.starts_with('-') => {
            eprintln!("error: unknown option `{other}`");
            eprintln!("Run `kalpa --help` for usage information.");
            Err(2)
        }
        other => {
            eprintln!("error: unknown subcommand `{other}`");
            eprintln!("Run `kalpa --help` for usage information.");
            Err(2)
        }
    }
}

fn cmd_help(rest: Vec<String>) -> Result<(), u8> {
    let Some(sub) = rest.first() else {
        let _ = write!(io::stdout().lock(), "{TOP_HELP}");
        return Ok(());
    };
    if rest.len() > 1 {
        eprintln!("error: `kalpa help` accepts at most one subcommand name");
        return Err(2);
    }
    match sub.as_str() {
        "new" => run_cli(["new".to_string(), "--help".to_string()]),
        "init" => run_cli(["init".to_string(), "--help".to_string()]),
        "run" => workflow::cmd_run(vec!["--help".to_string()]),
        "fmt" => workflow::cmd_fmt(vec!["--help".to_string()]),
        "lint" => workflow::cmd_lint(vec!["--help".to_string()]),
        "transpile" => workflow::cmd_transpile(vec!["--help".to_string()]),
        "doctor" => doctor::cmd_doctor(vec!["--help".to_string()]),
        other => {
            eprintln!("error: unknown subcommand `{other}`");
            Err(2)
        }
    }
}

#[derive(Default)]
struct ScaffoldCliFlags {
    positionals: Vec<String>,
    explicit_name: Option<String>,
    template: Option<TemplateKind>,
    kalpa_path: Option<PathBuf>,
    kalpa_git: Option<String>,
    branch: Option<String>,
    rev: Option<String>,
    tag: Option<String>,
    init_git: bool,
    force: bool,
}

fn parse_scaffold_flags(
    args: Vec<String>,
    allow_name_flag: bool,
    help_text: &str,
    subcmd: &str,
) -> Result<Option<ScaffoldCliFlags>, u8> {
    let mut parsed = ScaffoldCliFlags {
        init_git: true,
        ..Default::default()
    };
    let mut iter = args.into_iter();
    let mut positional_only = false;

    while let Some(arg) = iter.next() {
        if positional_only {
            parsed.positionals.push(arg);
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "-h" | "--help" => {
                let _ = write!(io::stdout().lock(), "{help_text}");
                return Ok(None);
            }
            "--no-git" => parsed.init_git = false,
            "--force" => parsed.force = true,
            "-t" | "--template" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `{arg}` requires a template (`3d`, `hud`, `headless`)");
                    return Err(2);
                };
                match TemplateKind::parse_name(&val) {
                    Ok(t) => parsed.template = Some(t),
                    Err(err) => {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
            }
            "--name" if allow_name_flag => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--name` requires a package name");
                    return Err(2);
                };
                parsed.explicit_name = Some(val);
            }
            "--kalpa-path" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--kalpa-path` requires a directory");
                    return Err(2);
                };
                parsed.kalpa_path = Some(PathBuf::from(val));
            }
            "--kalpa-git" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--kalpa-git` requires a repository URL");
                    return Err(2);
                };
                parsed.kalpa_git = Some(val);
            }
            "--branch" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--branch` requires a branch name");
                    return Err(2);
                };
                parsed.branch = Some(val);
            }
            "--rev" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--rev` requires a commit SHA");
                    return Err(2);
                };
                parsed.rev = Some(val);
            }
            "--tag" => {
                let Some(val) = iter.next() else {
                    eprintln!("error: `--tag` requires a tag name");
                    return Err(2);
                };
                parsed.tag = Some(val);
            }
            other if other.starts_with("--template=") => {
                let val = &other["--template=".len()..];
                match TemplateKind::parse_name(val) {
                    Ok(t) => parsed.template = Some(t),
                    Err(err) => {
                        eprintln!("error: {err}");
                        return Err(2);
                    }
                }
            }
            other if allow_name_flag && other.starts_with("--name=") => {
                parsed.explicit_name = Some(other["--name=".len()..].to_string());
            }
            other if other.starts_with("--kalpa-path=") => {
                parsed.kalpa_path = Some(PathBuf::from(&other["--kalpa-path=".len()..]));
            }
            other if other.starts_with("--kalpa-git=") => {
                parsed.kalpa_git = Some(other["--kalpa-git=".len()..].to_string());
            }
            other if other.starts_with("--branch=") => {
                parsed.branch = Some(other["--branch=".len()..].to_string());
            }
            other if other.starts_with("--rev=") => {
                parsed.rev = Some(other["--rev=".len()..].to_string());
            }
            other if other.starts_with("--tag=") => {
                parsed.tag = Some(other["--tag=".len()..].to_string());
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}` for `kalpa {subcmd}`");
                return Err(2);
            }
            _ => parsed.positionals.push(arg),
        }
    }

    Ok(Some(parsed))
}

fn resolve_dep_source(flags: &ScaffoldCliFlags) -> Result<KalpaDepSource, u8> {
    if flags.kalpa_path.is_some() && flags.kalpa_git.is_some() {
        eprintln!("error: cannot combine `--kalpa-path` and `--kalpa-git`");
        return Err(2);
    }

    let has_git_selector = flags.branch.is_some() || flags.rev.is_some() || flags.tag.is_some();
    if has_git_selector && flags.kalpa_git.is_none() {
        eprintln!("error: `--branch`, `--rev`, and `--tag` require `--kalpa-git <URL>`");
        return Err(2);
    }

    if let Some(url) = &flags.kalpa_git {
        if url.is_empty() {
            eprintln!("error: `--kalpa-git` URL cannot be empty");
            return Err(2);
        }
        let selector_count = usize::from(flags.branch.is_some())
            + usize::from(flags.rev.is_some())
            + usize::from(flags.tag.is_some());
        if selector_count > 1 {
            eprintln!("error: specify at most one of `--branch`, `--rev`, or `--tag`");
            return Err(2);
        }
        return Ok(KalpaDepSource::Git {
            url: url.clone(),
            branch: flags.branch.clone(),
            rev: flags.rev.clone(),
            tag: flags.tag.clone(),
        });
    }

    if let Some(path) = &flags.kalpa_path {
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        return Ok(KalpaDepSource::Path(resolved));
    }

    match detect_kalpa_workspace_root() {
        Some(root) => Ok(KalpaDepSource::Path(root)),
        None => {
            eprintln!(
                "error: could not auto-detect the Kalpa workspace root (`crates/kalpa_runtime`)."
            );
            eprintln!("hint: pass `--kalpa-path <DIR>`, `--kalpa-git <URL>`, or set `KALPA_ROOT`.");
            Err(1)
        }
    }
}

fn cmd_new(args: Vec<String>) -> Result<(), u8> {
    let Some(flags) = parse_scaffold_flags(args, false, NEW_HELP, "new")? else {
        return Ok(());
    };

    if flags.positionals.is_empty() {
        eprintln!("error: missing required `<NAME>` argument for `kalpa new`");
        eprintln!("Run `kalpa new --help` for usage information.");
        return Err(2);
    }
    if flags.positionals.len() > 2 {
        eprintln!("error: too many positional arguments for `kalpa new`");
        return Err(2);
    }

    let name = flags.positionals[0].clone();
    let target_dir = flags
        .positionals
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&name));
    let template = flags.template.unwrap_or(TemplateKind::ThreeD);
    let dep_source = resolve_dep_source(&flags)?;

    let opts = ScaffoldOptions {
        name: name.clone(),
        target_dir: target_dir.clone(),
        template,
        dep_source,
        init_git: flags.init_git,
        force: flags.force,
        is_init: false,
    };

    let written = match scaffold_project(&opts) {
        Ok(files) => files,
        Err(err) => {
            eprintln!("error: {err}");
            return Err(1);
        }
    };

    print_scaffold_success(&name, &target_dir, template, written.len(), false);
    Ok(())
}

fn cmd_init(args: Vec<String>) -> Result<(), u8> {
    let Some(flags) = parse_scaffold_flags(args, true, INIT_HELP, "init")? else {
        return Ok(());
    };

    if flags.positionals.len() > 1 {
        eprintln!("error: `kalpa init` accepts at most one `[DIR]` argument");
        return Err(2);
    }

    let target_dir = flags
        .positionals
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let name = match &flags.explicit_name {
        Some(n) => n.clone(),
        None => match infer_package_name_from_dir(&target_dir) {
            Ok(inferred) => inferred,
            Err(err) => {
                eprintln!("error: {err}");
                return Err(1);
            }
        },
    };
    let template = flags.template.unwrap_or(TemplateKind::ThreeD);
    let dep_source = resolve_dep_source(&flags)?;

    let opts = ScaffoldOptions {
        name: name.clone(),
        target_dir: target_dir.clone(),
        template,
        dep_source,
        init_git: flags.init_git,
        force: flags.force,
        is_init: true,
    };

    let written = match scaffold_project(&opts) {
        Ok(files) => files,
        Err(err) => {
            eprintln!("error: {err}");
            return Err(1);
        }
    };

    print_scaffold_success(&name, &target_dir, template, written.len(), true);
    Ok(())
}

fn print_scaffold_success(
    name: &str,
    target_dir: &Path,
    template: TemplateKind,
    file_count: usize,
    is_init: bool,
) {
    let verb = if is_init { "Initialized" } else { "Created" };
    println!(
        "{verb} Kalpa project `{name}` (template: {}, {file_count} files) in `{}`",
        template.as_str(),
        target_dir.display()
    );
    println!();
    println!("Next steps:");
    if !is_init || target_dir != Path::new(".") {
        println!("    cd {}", target_dir.display());
    }
    println!("    kalpa doctor");
    println!("    kalpa run");
}

#[cfg(test)]
mod tests {
    use super::*;
    use kratu::HostSchema;
    use kratu::lint::{LintConfig, lint_kratu};

    #[test]
    fn validates_package_names_and_module_idents() {
        assert!(scaffold::validate_package_name("my-game").is_ok());
        assert!(scaffold::validate_package_name("_demo_2").is_ok());
        assert!(scaffold::validate_package_name("").is_err());
        assert!(scaffold::validate_package_name("1game").is_err());
        assert!(scaffold::validate_package_name("my game").is_err());
        assert!(scaffold::validate_package_name("match").is_err());
        assert_eq!(scaffold::to_kratu_module_ident("My-Game"), "my_game");
    }

    #[test]
    fn all_templates_generate_valid_formatted_lint_clean_kratu_and_safe_rust() {
        let fake_root = PathBuf::from("/tmp/kalpa-workspace");
        let schema = HostSchema::standard();

        for template in [
            TemplateKind::ThreeD,
            TemplateKind::Hud,
            TemplateKind::Headless,
        ] {
            for dep_source in [
                KalpaDepSource::Path(fake_root.clone()),
                KalpaDepSource::Git {
                    url: "https://example.com/kalpa.git".to_string(),
                    branch: Some("main".to_string()),
                    rev: None,
                    tag: None,
                },
            ] {
                let opts = ScaffoldOptions {
                    name: "star-runner".to_string(),
                    target_dir: PathBuf::from("/tmp/star-runner"),
                    template,
                    dep_source,
                    init_git: false,
                    force: false,
                    is_init: false,
                };
                let files = templates::render_template_files(&opts);

                let cargo_toml = files
                    .iter()
                    .find(|f| f.rel_path == std::path::Path::new("Cargo.toml"))
                    .expect("Cargo.toml present");
                assert!(cargo_toml.contents.contains("default-features = false"));
                assert!(cargo_toml.contents.contains("kratu-jit"));
                assert!(cargo_toml.contents.contains("dev-dylib"));
                assert!(!cargo_toml.contents.contains("bevy_egui"));

                let main_rs = files
                    .iter()
                    .find(|f| f.rel_path == std::path::Path::new("src/main.rs"))
                    .expect("src/main.rs present");
                assert!(main_rs.contents.contains("#![forbid(unsafe_code)]"));
                assert!(!main_rs.contents.contains(".unwrap("));
                assert!(!main_rs.contents.contains(".expect("));
                assert!(!main_rs.contents.contains("panic!("));

                let kratu_file = files
                    .iter()
                    .find(|f| f.rel_path == std::path::Path::new("assets/scripts/main.kratu"))
                    .expect("main.kratu present");
                let parsed = kratu::parse(&kratu_file.contents);
                assert!(
                    parsed.diagnostics.is_empty(),
                    "template `{}` parse diagnostics: {:?}",
                    template.as_str(),
                    parsed.diagnostics
                );

                let formatted = kratu::fmt::format_kratu(&kratu_file.contents)
                    .expect("template kratu must format");
                assert_eq!(
                    kratu_file.contents,
                    formatted,
                    "template `{}` main.kratu must be canonically formatted",
                    template.as_str()
                );

                let report = lint_kratu(&kratu_file.contents, &schema, &LintConfig::default());
                assert!(
                    report.diagnostics.is_empty(),
                    "template `{}` lint diagnostics: {:?}",
                    template.as_str(),
                    report.diagnostics
                );

                let mir = kratu::analyze(&parsed, &schema).expect("analyze template kratu");
                let transpiled = kratu::transpile_rust(&mir).expect("transpile template kratu");
                assert!(transpiled.contains("#![forbid(unsafe_code)]"));
            }
        }
    }

    #[test]
    fn cli_usage_errors_return_exit_code_2() {
        assert_eq!(run_cli(["unknown-cmd".to_string()]), Err(2));
        assert_eq!(run_cli(["--bogus".to_string()]), Err(2));
        assert_eq!(run_cli(["new".to_string()]), Err(2));
        assert_eq!(
            run_cli([
                "new".to_string(),
                "demo".to_string(),
                "--branch".to_string(),
                "main".to_string()
            ]),
            Err(2)
        );
        assert_eq!(
            run_cli([
                "new".to_string(),
                "demo".to_string(),
                "--kalpa-path".to_string(),
                ".".to_string(),
                "--kalpa-git".to_string(),
                "https://example.com/kalpa.git".to_string(),
            ]),
            Err(2)
        );
    }

    #[test]
    fn cli_help_version_and_scaffold_flag_parsing_edge_cases() {
        assert_eq!(run_cli(Vec::<String>::new()), Ok(()));
        assert_eq!(run_cli(["--help".to_string()]), Ok(()));
        assert_eq!(run_cli(["-V".to_string()]), Ok(()));
        assert_eq!(run_cli(["help".to_string()]), Ok(()));
        for sub in ["new", "init", "run", "fmt", "lint", "transpile", "doctor"] {
            assert_eq!(run_cli(["help".to_string(), sub.to_string()]), Ok(()));
        }
        assert_eq!(
            run_cli(["help".to_string(), "new".to_string(), "extra".to_string()]),
            Err(2)
        );
        assert_eq!(run_cli(["help".to_string(), "bogus".to_string()]), Err(2));

        // Missing option values & invalid templates
        for args in [
            vec!["new", "demo", "-t"],
            vec!["new", "demo", "--template", "2d"],
            vec!["new", "demo", "--template=2d"],
            vec!["new", "demo", "--kalpa-path"],
            vec!["new", "demo", "--kalpa-git"],
            vec!["new", "demo", "--kalpa-git="],
            vec!["new", "demo", "--branch"],
            vec!["new", "demo", "--rev"],
            vec!["new", "demo", "--tag"],
            vec!["new", "demo", "--unknown"],
            vec!["new", "a", "b", "c"],
            vec!["init", "--name"],
            vec!["init", "dir1", "dir2"],
            vec![
                "new",
                "demo",
                "--kalpa-git",
                "https://example.com/k.git",
                "--branch",
                "main",
                "--tag",
                "v1",
            ],
            vec!["new", "demo", "--rev", "abc"],
            vec!["new", "demo", "--tag", "v1"],
        ] {
            let owned: Vec<String> = args.into_iter().map(str::to_string).collect();
            assert_eq!(
                run_cli(owned.clone()),
                Err(2),
                "expected Err(2) for {owned:?}"
            );
        }

        // `--` separator passes `-invalid-name` as positional name (rejected with Err(1) by validate_package_name)
        assert_eq!(
            run_cli([
                "new".to_string(),
                "--kalpa-git=https://example.com/kalpa.git".to_string(),
                "--".to_string(),
                "-leading-dash".to_string(),
            ]),
            Err(1)
        );

        // `parse_scaffold_flags` accepts `--flag=value` syntax for `init`
        let parsed = parse_scaffold_flags(
            vec![
                "--name=custom-app".to_string(),
                "--template=hud".to_string(),
                "--kalpa-git=https://example.com/kalpa.git".to_string(),
                "--branch=dev".to_string(),
                "--no-git".to_string(),
                "--force".to_string(),
                "--".to_string(),
                "target-dir".to_string(),
            ],
            true,
            INIT_HELP,
            "init",
        )
        .expect("parse flags")
        .expect("not help");
        assert_eq!(parsed.explicit_name.as_deref(), Some("custom-app"));
        assert_eq!(parsed.template, Some(TemplateKind::Hud));
        assert_eq!(
            parsed.kalpa_git.as_deref(),
            Some("https://example.com/kalpa.git")
        );
        assert_eq!(parsed.branch.as_deref(), Some("dev"));
        assert!(!parsed.init_git);
        assert!(parsed.force);
        assert_eq!(parsed.positionals, vec!["target-dir"]);

        // `--rev=` and `--tag=` and `--kalpa-path=` parsing
        let parsed_rev = parse_scaffold_flags(
            vec![
                "--kalpa-git=https://example.com/k.git".to_string(),
                "--rev=deadbeef".to_string(),
            ],
            false,
            NEW_HELP,
            "new",
        )
        .expect("parse")
        .expect("not help");
        assert_eq!(parsed_rev.rev.as_deref(), Some("deadbeef"));

        let parsed_tag = parse_scaffold_flags(
            vec![
                "--kalpa-git=https://example.com/k.git".to_string(),
                "--tag=v0.1.0".to_string(),
            ],
            false,
            NEW_HELP,
            "new",
        )
        .expect("parse")
        .expect("not help");
        assert_eq!(parsed_tag.tag.as_deref(), Some("v0.1.0"));

        let parsed_path = parse_scaffold_flags(
            vec!["--kalpa-path=/tmp/kalpa".to_string()],
            false,
            NEW_HELP,
            "new",
        )
        .expect("parse")
        .expect("not help");
        assert_eq!(parsed_path.kalpa_path, Some(PathBuf::from("/tmp/kalpa")));
    }
}
