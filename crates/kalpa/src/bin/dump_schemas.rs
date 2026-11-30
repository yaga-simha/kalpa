#![forbid(unsafe_code)]
//! CLI binary dumping the active Kalpa host schema manifest to `.kalpa/schema_manifest.json`.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".kalpa/schema_manifest.json"));

    match kalpa::dump_schema_manifest(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!(
                "kalpa-dump-schemas: failed to write `{}`: {err}",
                path.display()
            );
            ExitCode::FAILURE
        }
    }
}
