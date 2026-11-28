#![forbid(unsafe_code)]
//! Binary entrypoint for the `kalpa` CLI.

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match kalpa_cli::run_cli(env::args().skip(1)) {
        Ok(()) => ExitCode::from(0),
        Err(code) => ExitCode::from(code),
    }
}
