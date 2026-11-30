#![forbid(unsafe_code)]
//! Optional `<module>.kratu.layout` JSON sidecar read/write helpers for visual canvas coordinates.
//!
//! # Intent
//! Store visual editor node positions (`[x, y]`), collapse state, and group metadata alongside
//! `.kratu` scripts without polluting or rewriting lossless `rowan` CST `@meta(...)` attributes
//! unless explicitly synced.
//!
//! # How It Delivers
//! Provides [`ModuleLayoutSidecar`], [`NodeLayout`], [`sidecar_path_for_module`],
//! [`read_layout_sidecar`], and [`write_layout_sidecar`] backed by deterministic `BTreeMap`
//! ordering and `serde_json`.
//!
//! # Constraints & Order of Operations
//! - Enforces `#![forbid(unsafe_code)]` with zero panics (`.unwrap()` / `.expect()` forbidden).
//! - Missing sidecar files return `Ok(None)` cleanly so non-visual workflows remain unaffected.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Visual canvas layout metadata for a single node inside a `.kratu` module.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeLayout {
    /// 2D canvas coordinates `[x, y]`.
    pub pos: [f32; 2],
    /// Optional visual collapse flag in the node graph editor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collapsed: Option<bool>,
    /// Optional visual group label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

/// Optional `<module>.kratu.layout` JSON sidecar storing canvas node coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModuleLayoutSidecar {
    /// Schema format version (currently `1`).
    pub version: u32,
    /// Per-declaration node layout keyed by canonical symbol name (`BTreeMap` for stable diffs).
    #[serde(default)]
    pub nodes: BTreeMap<String, NodeLayout>,
}

impl Default for ModuleLayoutSidecar {
    fn default() -> Self {
        Self {
            version: 1,
            nodes: BTreeMap::new(),
        }
    }
}

impl ModuleLayoutSidecar {
    /// Creates an empty version-1 layout sidecar.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the `[x, y]` canvas position for `node_id`, if present.
    pub fn get_pos(&self, node_id: &str) -> Option<[f32; 2]> {
        self.nodes.get(node_id).map(|n| n.pos)
    }

    /// Inserts or updates the `[x, y]` canvas position for `node_id`.
    pub fn set_pos(&mut self, node_id: impl Into<String>, pos: [f32; 2]) {
        let entry = self.nodes.entry(node_id.into()).or_default();
        entry.pos = pos;
    }
}

/// Computes the `<module>.kratu.layout` sidecar path for a `.kratu` module file path.
///
/// For example, `assets/scripts/cube.kratu` maps to `assets/scripts/cube.kratu.layout`.
pub fn sidecar_path_for_module(module_path: &Path) -> PathBuf {
    let mut os = module_path.as_os_str().to_os_string();
    os.push(".layout");
    PathBuf::from(os)
}

/// Reads an optional `<module>.kratu.layout` JSON sidecar from `path`.
///
/// Returns `Ok(None)` when the sidecar file does not exist (`ErrorKind::NotFound`),
/// `Ok(Some(sidecar))` on valid JSON, or `Err(message)` on I/O or JSON parse failure.
pub fn read_layout_sidecar(path: &Path) -> Result<Option<ModuleLayoutSidecar>, String> {
    let raw = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(format!(
                "failed to read layout sidecar `{}`: {err}",
                path.display()
            ));
        }
    };
    let parsed = serde_json::from_str::<ModuleLayoutSidecar>(&raw).map_err(|err| {
        format!(
            "failed to parse layout sidecar `{}`: {err}",
            path.display()
        )
    })?;
    Ok(Some(parsed))
}

/// Writes `sidecar` as pretty-printed JSON to `path`, creating parent directories if needed.
pub fn write_layout_sidecar(path: &Path, sidecar: &ModuleLayoutSidecar) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create directory `{}` for layout sidecar: {err}",
                parent.display()
            )
        })?;
    }
    let mut json = serde_json::to_string_pretty(sidecar)
        .map_err(|err| format!("failed to serialize layout sidecar: {err}"))?;
    json.push('\n');
    fs::write(path, json).map_err(|err| {
        format!(
            "failed to write layout sidecar `{}`: {err}",
            path.display()
        )
    })
}
