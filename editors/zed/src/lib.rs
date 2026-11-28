#![forbid(unsafe_code)]
//! Zed editor extension (`zed_kratu`) launching the `kratu-lsp` language server.
//!
//! # Intent
//! Connect `.kratu` buffers inside the Zed editor to the synchronous `kratu-lsp`
//! binary with zero manual setup when working inside the `kalpa` repository or with `kratu-lsp`
//! installed on `PATH`.
//!
//! # How It Delivers
//! Implements [`zed::Extension`] on `KratuExtension` and registers it via
//! `zed::register_extension!`. On `language_server_command`, `KratuExtension::resolve_server_binary`
//! probes candidate binary locations in priority order and returns a [`Command`] inheriting the
//! worktree's shell environment.
//!
//! # Constraints & Order of Operations
//! - **Strict safety:** Enforces `#![forbid(unsafe_code)]`.
//! - **WASI sandbox compatibility:** Zed extensions run inside a WASI/Wasm sandbox where probing
//!   host filesystem paths directly can be restricted; `KratuExtension::resolve_server_binary`
//!   falls back to `worktree.read_text_file("<rel>.d")` to detect Cargo-built binaries cleanly.
//! - **Platform suffix:** Uses `zed::current_platform()` to append `.exe` on Windows.
//!
//! # Outcomes
//! Launches `kratu-lsp` over stdio so Zed receives live `< 1 ms` diagnostics, rich hover cards,
//! completions, go-to-definition, and document symbols for `.kratu` files.
//!
//! # Examples
//!
//! Users can also override the binary path explicitly in Zed's `settings.json`:
//!
//! ```json
//! {
//!   "lsp": {
//!     "kratu-lsp": {
//!       "binary": { "path": "/custom/path/to/kratu-lsp" }
//!     }
//!   }
//! }
//! ```

use zed_extension_api::{
    self as zed, Command, LanguageServerId, Os, Result, Worktree, settings::LspSettings,
};

/// Language server identifier matching `editors/zed/extension.toml` and the `kratu-lsp` binary name.
const SERVER_ID: &str = "kratu-lsp";

/// Workspace-relative Cargo build output paths probed when `kratu-lsp` is not configured or on `PATH`.
const FALLBACK_PATHS: &[&str] = &[
    "target/release/kratu-lsp",
    "target/debug/kratu-lsp",
    "target-lsp/debug/kratu-lsp",
];

/// Zed extension host state for Kratu language support.
struct KratuExtension;

impl KratuExtension {
    /// Resolves the filesystem path to the `kratu-lsp` executable for the active `worktree`.
    ///
    /// # Order of Precedence
    /// 1. Explicit `lsp.kratu-lsp.binary.path` from Zed [`LspSettings`].
    /// 2. `kratu-lsp` discovered on the worktree's `PATH` via `worktree.which`.
    /// 3. Workspace-relative [`FALLBACK_PATHS`] (checked via `which`, `Path::is_file`, and Cargo's
    ///    `.d` depfile via `worktree.read_text_file` inside Zed's WASI sandbox).
    ///
    /// # Outcomes
    /// Returns `Some(path)` on the first match, or `None` if no binary could be located.
    fn resolve_server_binary(&self, worktree: &Worktree) -> Option<String> {
        if let Ok(settings) = LspSettings::for_worktree(SERVER_ID, worktree)
            && let Some(path) = settings.binary.and_then(|binary| binary.path)
        {
            return Some(path);
        }

        if let Some(path) = worktree.which(SERVER_ID) {
            return Some(path);
        }

        let (os, _) = zed::current_platform();
        let exe_suffix = if matches!(os, Os::Windows) {
            ".exe"
        } else {
            ""
        };
        let root = worktree.root_path();
        let root_trimmed = root.trim_end_matches(['/', '\\']);

        for rel in FALLBACK_PATHS {
            let rel_bin = format!("{rel}{exe_suffix}");
            let abs_bin = format!("{root_trimmed}/{rel_bin}");

            if let Some(found) = worktree.which(&abs_bin) {
                return Some(found);
            }
            if std::path::Path::new(&abs_bin).is_file() {
                return Some(abs_bin);
            }
            // Cargo writes a UTF-8 `.d` depfile next to built binaries; `read_text_file`
            // probes worktree-relative files cleanly inside Zed's WASI sandbox.
            if worktree.read_text_file(&format!("{rel}.d")).is_ok() {
                return Some(abs_bin);
            }
        }

        None
    }
}

impl zed::Extension for KratuExtension {
    /// Creates a new stateless [`KratuExtension`] instance.
    fn new() -> Self {
        Self
    }

    /// Returns the launch [`Command`] for `kratu-lsp` or a descriptive error if the binary is missing.
    ///
    /// # Constraints
    /// Rejects any `language_server_id` other than [`SERVER_ID`] (`"kratu-lsp"`).
    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<Command> {
        if language_server_id.as_ref() != SERVER_ID {
            return Err(format!("unsupported language server: {language_server_id}"));
        }

        let command = self.resolve_server_binary(worktree).ok_or_else(|| {
            format!(
                "kratu-lsp binary not found on PATH or in workspace ({})",
                FALLBACK_PATHS.join(", ")
            )
        })?;

        Ok(Command {
            command,
            args: Vec::new(),
            env: worktree.shell_env(),
        })
    }
}

zed::register_extension!(KratuExtension);
