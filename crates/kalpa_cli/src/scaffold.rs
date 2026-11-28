//! Project scaffolding core for `kalpa new` and `kalpa init`.
//!
//! # Intent
//! Validate package names, locate the Kalpa workspace when scaffolding local path-based
//! projects, and materialize self-contained Bevy `0.20.1` + Kalpa + Kratu starter projects
//! safely without overwriting existing files unless `--force` is passed.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::templates;

/// Starter template kind supported by `kalpa new` and `kalpa init`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateKind {
    /// Minimal 3D Bevy `0.20.1` + `KalpaPlugin` app driven by a live `.kratu` script.
    ThreeD,
    /// 3D app with native `bevy_feathers` overlay HUD and live `.wesl` hologram shader.
    Hud,
    /// Windowless `MinimalPlugins` simulation host running `.kratu` scripts in `FixedUpdate`.
    Headless,
}

impl TemplateKind {
    /// Parses a template name (`3d`, `hud`, `headless`).
    pub fn parse_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "3d" => Ok(Self::ThreeD),
            "hud" => Ok(Self::Hud),
            "headless" => Ok(Self::Headless),
            other => Err(format!(
                "unknown template `{other}`; expected one of: `3d`, `hud`, `headless`"
            )),
        }
    }

    /// Returns the canonical CLI name for this template.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeD => "3d",
            Self::Hud => "hud",
            Self::Headless => "headless",
        }
    }

    /// Returns a short one-line description for help and README output.
    pub fn description(self) -> &'static str {
        match self {
            Self::ThreeD => {
                "Minimal 3D Bevy 0.20.1 + KalpaPlugin scene driven by scripts/main.kratu"
            }
            Self::Hud => "3D scene with native bevy_feathers HUD + live shaders/hologram.wesl",
            Self::Headless => {
                "Windowless MinimalPlugins simulation host running scripts/main.kratu"
            }
        }
    }
}

/// Source specification for `kalpa_abi`, `kalpa_sync`, and `kalpa_runtime` in generated `Cargo.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KalpaDepSource {
    /// Local filesystem path to the Kalpa repository root containing `crates/`.
    Path(PathBuf),
    /// Git repository URL with optional branch, revision, or tag selector.
    Git {
        /// Git repository URL.
        url: String,
        /// Optional git branch.
        branch: Option<String>,
        /// Optional git commit SHA.
        rev: Option<String>,
        /// Optional git tag.
        tag: Option<String>,
    },
}

/// Options controlling project generation for `new` and `init`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScaffoldOptions {
    /// Cargo package name (validated crate identifier).
    pub name: String,
    /// Destination directory where files will be written.
    pub target_dir: PathBuf,
    /// Template to generate.
    pub template: TemplateKind,
    /// Dependency source for Kalpa runtime crates.
    pub dep_source: KalpaDepSource,
    /// Whether to run `git init` when not already inside a git repository.
    pub init_git: bool,
    /// Whether existing files / non-empty target directories may be overwritten.
    pub force: bool,
    /// True when invoked via `kalpa init` (allows existing directory), false for `kalpa new`.
    pub is_init: bool,
}

/// Single in-memory file planned for a scaffolded project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedFile {
    /// Path relative to the generated project root.
    pub rel_path: PathBuf,
    /// UTF-8 file contents.
    pub contents: String,
}

/// Rust keywords (2024 edition + reserved) rejected as Cargo package names.
const RUST_KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
    "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
    "return", "self", "Self", "static", "struct", "super", "trait", "true", "try", "type",
    "typeof", "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

/// Returns `true` if `dir` looks like a Kalpa repository root containing `crates/kalpa_*`.
pub fn is_kalpa_workspace_root(dir: &Path) -> bool {
    dir.join("crates/kalpa_abi/Cargo.toml").is_file()
        && dir.join("crates/kalpa_sync/Cargo.toml").is_file()
        && dir.join("crates/kalpa_runtime/Cargo.toml").is_file()
        && dir.join("crates/kratu/Cargo.toml").is_file()
}

/// Attempts to locate the Kalpa repository root automatically.
///
/// Search order:
/// 1. `KALPA_ROOT` environment variable (if set and valid).
/// 2. Compile-time workspace root derived from `CARGO_MANIFEST_DIR`.
/// 3. Ancestors of the current working directory.
pub fn detect_kalpa_workspace_root() -> Option<PathBuf> {
    if let Some(env_root) = env::var_os("KALPA_ROOT") {
        let candidate = PathBuf::from(env_root);
        if is_kalpa_workspace_root(&candidate) {
            return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }

    if let Some(compile_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        let candidate = compile_root.to_path_buf();
        if is_kalpa_workspace_root(&candidate) {
            return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }

    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if is_kalpa_workspace_root(ancestor) {
                return Some(fs::canonicalize(ancestor).unwrap_or_else(|_| ancestor.to_path_buf()));
            }
        }
    }

    None
}

/// Validates a Cargo package name for a newly scaffolded Kalpa project.
pub fn validate_package_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("project name cannot be empty".to_string());
    }
    if name.len() > 64 {
        return Err(format!(
            "project name `{name}` is too long (maximum 64 characters)"
        ));
    }

    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err("project name cannot be empty".to_string());
    };
    if !first.is_ascii_alphabetic() && first != '_' {
        return Err(format!(
            "project name `{name}` must start with an ASCII letter or `_`"
        ));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return Err(format!(
            "project name `{name}` may only contain ASCII letters, digits, `-`, and `_`"
        ));
    }
    if name.chars().all(|c| c == '_' || c == '-') {
        return Err(format!(
            "project name `{name}` must contain at least one letter or digit"
        ));
    }
    if RUST_KEYWORDS.contains(&name) {
        return Err(format!(
            "project name `{name}` is a reserved Rust keyword; choose a different name"
        ));
    }
    Ok(())
}

/// Converts a Cargo package name (e.g. `my-game`) into a valid lowercase Kratu module identifier (`my_game`).
pub fn to_kratu_module_ident(pkg_name: &str) -> String {
    let mut out = String::with_capacity(pkg_name.len());
    for (idx, ch) in pkg_name.chars().enumerate() {
        let mapped = if ch == '-' {
            '_'
        } else {
            ch.to_ascii_lowercase()
        };
        if idx == 0 && mapped.is_ascii_digit() {
            out.push('_');
        }
        out.push(mapped);
    }
    if out.is_empty() || RUST_KEYWORDS.contains(&out.as_str()) {
        out.push_str("_app");
    }
    out
}

/// Derives a sanitized Cargo package name from a directory path (for `kalpa init`).
pub fn infer_package_name_from_dir(dir: &Path) -> Result<String, String> {
    let resolved = if dir == Path::new(".") {
        env::current_dir().map_err(|err| format!("failed to read current directory: {err}"))?
    } else {
        dir.to_path_buf()
    };

    let raw = resolved
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            format!(
                "cannot infer UTF-8 directory name from `{}`; pass `--name <NAME>`",
                resolved.display()
            )
        })?;

    let mut sanitized = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            sanitized.push(ch.to_ascii_lowercase());
        } else {
            sanitized.push('-');
        }
    }
    let trimmed = sanitized.trim_matches(|c| c == '-' || c == '_');
    let mut candidate = if trimmed.is_empty() {
        "kalpa-app".to_string()
    } else {
        trimmed.to_string()
    };
    if let Some(first) = candidate.chars().next()
        && !first.is_ascii_alphabetic()
        && first != '_'
    {
        candidate.insert_str(0, "app-");
    }
    if RUST_KEYWORDS.contains(&candidate.as_str()) {
        candidate.push_str("-app");
    }
    validate_package_name(&candidate)?;
    Ok(candidate)
}

/// Plans all files to be created for `opts` without touching the filesystem.
pub fn plan_project_files(opts: &ScaffoldOptions) -> Result<Vec<GeneratedFile>, String> {
    validate_package_name(&opts.name)?;
    if let KalpaDepSource::Path(path) = &opts.dep_source
        && !is_kalpa_workspace_root(path)
    {
        return Err(format!(
            "Kalpa workspace not found at `{}` (missing `crates/kalpa_runtime/Cargo.toml`). \
             Pass `--kalpa-path <DIR>` or `--kalpa-git <URL>`.",
            path.display()
        ));
    }
    Ok(templates::render_template_files(opts))
}

/// Materializes a new Kalpa + Kratu project on disk and optionally initializes git.
pub fn scaffold_project(opts: &ScaffoldOptions) -> Result<Vec<PathBuf>, String> {
    let planned = plan_project_files(opts)?;

    if opts.is_init {
        if opts.target_dir.exists() && !opts.target_dir.is_dir() {
            return Err(format!(
                "target path `{}` exists and is not a directory",
                opts.target_dir.display()
            ));
        }
    } else if opts.target_dir.exists() {
        if !opts.target_dir.is_dir() {
            return Err(format!(
                "target path `{}` already exists and is not a directory",
                opts.target_dir.display()
            ));
        }
        if !opts.force {
            let mut entries = fs::read_dir(&opts.target_dir).map_err(|err| {
                format!(
                    "failed to inspect target directory `{}`: {err}",
                    opts.target_dir.display()
                )
            })?;
            if entries
                .next()
                .transpose()
                .map_err(|err| err.to_string())?
                .is_some()
            {
                return Err(format!(
                    "destination `{}` already exists and is not empty (pass `--force` to overwrite)",
                    opts.target_dir.display()
                ));
            }
        }
    }

    if !opts.force {
        for file in &planned {
            let dest = opts.target_dir.join(&file.rel_path);
            if dest.exists() {
                return Err(format!(
                    "refusing to overwrite existing file `{}` (pass `--force` to overwrite)",
                    dest.display()
                ));
            }
        }
    }

    fs::create_dir_all(&opts.target_dir).map_err(|err| {
        format!(
            "failed to create directory `{}`: {err}",
            opts.target_dir.display()
        )
    })?;

    let mut written = Vec::with_capacity(planned.len());
    for file in &planned {
        let dest = opts.target_dir.join(&file.rel_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                format!("failed to create directory `{}`: {err}", parent.display())
            })?;
        }
        fs::write(&dest, &file.contents)
            .map_err(|err| format!("failed to write `{}`: {err}", dest.display()))?;
        written.push(dest);
    }

    if opts.init_git {
        maybe_init_git(&opts.target_dir);
    }

    Ok(written)
}

/// Initializes a git repository in `target_dir` if not already inside an existing worktree.
fn maybe_init_git(target_dir: &Path) {
    let inside_worktree = Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .current_dir(target_dir)
        .output();

    if let Ok(output) = inside_worktree
        && output.status.success()
        && String::from_utf8_lossy(&output.stdout).trim() == "true"
    {
        return;
    }

    match Command::new("git")
        .arg("init")
        .current_dir(target_dir)
        .output()
    {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            eprintln!(
                "warning: `git init` exited with {}: {}",
                output.status,
                stderr.trim()
            );
        }
        Err(err) => {
            eprintln!("warning: skipping `git init` ({err})");
        }
    }
}
