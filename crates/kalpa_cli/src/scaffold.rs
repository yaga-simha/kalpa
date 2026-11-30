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
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
        if let Some(parent) = dest.parent()
            && parent != opts.target_dir.as_path()
        {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(tag: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "kalpa_cli_scaffold_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn template_kind_parse_name_and_metadata() {
        assert_eq!(TemplateKind::parse_name("3d"), Ok(TemplateKind::ThreeD));
        assert_eq!(TemplateKind::parse_name(" 3D "), Ok(TemplateKind::ThreeD));
        assert_eq!(TemplateKind::parse_name("hud"), Ok(TemplateKind::Hud));
        assert_eq!(TemplateKind::parse_name("HUD"), Ok(TemplateKind::Hud));
        assert_eq!(
            TemplateKind::parse_name("headless"),
            Ok(TemplateKind::Headless)
        );
        assert!(TemplateKind::parse_name("2d").is_err());
        assert!(TemplateKind::parse_name("").is_err());

        assert_eq!(TemplateKind::ThreeD.as_str(), "3d");
        assert_eq!(TemplateKind::Hud.as_str(), "hud");
        assert_eq!(TemplateKind::Headless.as_str(), "headless");
        assert!(!TemplateKind::ThreeD.description().is_empty());
        assert!(!TemplateKind::Hud.description().is_empty());
        assert!(!TemplateKind::Headless.description().is_empty());
    }

    #[test]
    fn validate_package_name_edge_cases() {
        // Valid names
        assert!(validate_package_name("a").is_ok());
        assert!(validate_package_name("my-game").is_ok());
        assert!(validate_package_name("_demo_2").is_ok());
        assert!(validate_package_name("StarRunner").is_ok());
        let max_len = "a".repeat(64);
        assert!(validate_package_name(&max_len).is_ok());

        // Length limits
        assert!(validate_package_name("").is_err());
        let too_long = "a".repeat(65);
        assert!(validate_package_name(&too_long).is_err());

        // Invalid starting chars & characters
        assert!(validate_package_name("1game").is_err());
        assert!(validate_package_name("-game").is_err());
        assert!(validate_package_name("my game").is_err());
        assert!(validate_package_name("my_game!").is_err());
        assert!(validate_package_name("café").is_err());
        assert!(validate_package_name("🦀").is_err());
        assert!(validate_package_name("___").is_err());
        assert!(validate_package_name("_-").is_err());

        // Rust keywords (2024 + reserved)
        for kw in [
            "match", "async", "await", "dyn", "gen", "try", "crate", "self", "Self", "super",
            "virtual", "yield", "final", "override",
        ] {
            assert!(
                validate_package_name(kw).is_err(),
                "keyword `{kw}` should be rejected"
            );
        }
    }

    #[test]
    fn to_kratu_module_ident_normalizes_hyphens_digits_and_keywords() {
        assert_eq!(to_kratu_module_ident("My-Game"), "my_game");
        assert_eq!(to_kratu_module_ident("123app"), "_123app");
        assert_eq!(to_kratu_module_ident("match"), "match_app");
        assert_eq!(to_kratu_module_ident(""), "_app");
    }

    #[test]
    fn infer_package_name_from_dir_handles_edge_cases() {
        assert_eq!(
            infer_package_name_from_dir(Path::new("/tmp/my-cool-game")).expect("normal dir"),
            "my-cool-game"
        );
        assert_eq!(
            infer_package_name_from_dir(Path::new("/tmp/My Cool 🚀 App")).expect("unicode/space"),
            "my-cool---app"
        );
        assert_eq!(
            infer_package_name_from_dir(Path::new("/tmp/42-arena")).expect("leading digit"),
            "app-42-arena"
        );
        assert_eq!(
            infer_package_name_from_dir(Path::new("/tmp/match")).expect("keyword dir"),
            "match-app"
        );
        assert_eq!(
            infer_package_name_from_dir(Path::new("/tmp/---___")).expect("only punctuation"),
            "kalpa-app"
        );
        assert!(infer_package_name_from_dir(Path::new("/")).is_err());
        assert!(infer_package_name_from_dir(Path::new(".")).is_ok());
    }

    #[test]
    fn workspace_detection_and_validation_work() {
        let detected = detect_kalpa_workspace_root().expect("detect kalpa workspace in repo");
        assert!(is_kalpa_workspace_root(&detected));

        let tmp = TestTempDir::new("ws_check");
        assert!(!is_kalpa_workspace_root(tmp.path()));

        for crate_name in ["kalpa_abi", "kalpa_sync", "kalpa_runtime", "kratu"] {
            let dir = tmp.path().join("crates").join(crate_name);
            fs::create_dir_all(&dir).expect("create fake crate dir");
            fs::write(dir.join("Cargo.toml"), "[package]\nname = \"x\"\n")
                .expect("write fake Cargo.toml");
        }
        assert!(is_kalpa_workspace_root(tmp.path()));
    }

    #[test]
    fn plan_and_scaffold_project_enforce_paths_and_overwrite_rules() {
        let tmp = TestTempDir::new("scaffold_rules");
        let bad_ws_opts = ScaffoldOptions {
            name: "valid-name".to_string(),
            target_dir: tmp.path().join("proj1"),
            template: TemplateKind::Headless,
            dep_source: KalpaDepSource::Path(tmp.path().join("not_a_workspace")),
            init_git: false,
            force: false,
            is_init: false,
        };
        assert!(plan_project_files(&bad_ws_opts).is_err());

        let bad_name_opts = ScaffoldOptions {
            name: "1bad".to_string(),
            dep_source: KalpaDepSource::Git {
                url: "https://example.com/kalpa.git".to_string(),
                branch: None,
                rev: None,
                tag: None,
            },
            ..bad_ws_opts.clone()
        };
        assert!(plan_project_files(&bad_name_opts).is_err());

        // File blocking target_dir for `new` and `init`
        let file_blocker = tmp.path().join("blocker");
        fs::write(&file_blocker, "not a dir").expect("write blocker");
        let file_blocker_opts = ScaffoldOptions {
            name: "valid-name".to_string(),
            target_dir: file_blocker,
            dep_source: KalpaDepSource::Git {
                url: "https://example.com/kalpa.git".to_string(),
                branch: None,
                rev: None,
                tag: None,
            },
            ..bad_ws_opts
        };
        assert!(scaffold_project(&file_blocker_opts).is_err());
        assert!(
            scaffold_project(&ScaffoldOptions {
                is_init: true,
                ..file_blocker_opts
            })
            .is_err()
        );

        // Non-empty directory blocked for `new` unless `--force`
        let proj_dir = tmp.path().join("demo-proj");
        fs::create_dir_all(&proj_dir).expect("create demo dir");
        fs::write(proj_dir.join("README.md"), "existing").expect("write existing file");

        let new_opts = ScaffoldOptions {
            name: "demo-proj".to_string(),
            target_dir: proj_dir.clone(),
            template: TemplateKind::ThreeD,
            dep_source: KalpaDepSource::Git {
                url: "https://example.com/kalpa.git".to_string(),
                branch: Some("main".to_string()),
                rev: None,
                tag: None,
            },
            init_git: false,
            force: false,
            is_init: false,
        };
        assert!(scaffold_project(&new_opts).is_err());

        // `init` without `--force` refuses when a target file (`README.md`) already exists
        let init_opts = ScaffoldOptions {
            is_init: true,
            ..new_opts
        };
        assert!(scaffold_project(&init_opts).is_err());

        // `init` with `--force` succeeds and overwrites
        let forced = scaffold_project(&ScaffoldOptions {
            force: true,
            ..init_opts
        })
        .expect("forced init should succeed");
        assert_eq!(forced.len(), 7);
        assert!(proj_dir.join("Cargo.toml").is_file());
        assert!(!proj_dir.join(".git").exists());
    }

    #[test]
    fn scaffold_project_with_init_git_initializes_repo_outside_worktree() {
        let tmp = TestTempDir::new("init_git");
        let proj_dir = tmp.path().join("git-demo");
        let opts = ScaffoldOptions {
            name: "git-demo".to_string(),
            target_dir: proj_dir.clone(),
            template: TemplateKind::Headless,
            dep_source: KalpaDepSource::Git {
                url: "https://example.com/kalpa.git".to_string(),
                branch: None,
                rev: None,
                tag: Some("v0.1.0".to_string()),
            },
            init_git: true,
            force: false,
            is_init: false,
        };
        let written = scaffold_project(&opts).expect("scaffold with git init");
        assert_eq!(written.len(), 7);
        assert!(proj_dir.join(".git").is_dir());
    }
}
