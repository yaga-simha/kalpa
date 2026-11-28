# `crates/kalpa_cli` — Control Rules

- **Crate Role:** Zero-Bevy CLI (`kalpa`) for bootstrapping new Kalpa + Kratu Bevy `0.20.1` projects (`new`, `init`), running projects (`run`), formatting/linting/transpiling `.kratu` scripts (`fmt`, `lint`, `transpile`), and checking local toolchain health (`doctor`).
- **Safety & Isolation:**
  - Enforce `#![forbid(unsafe_code)]` across the entire crate.
  - **Zero `bevy*`, `tokio`, `salsa`, `clap`, `syn`, `quote`, or UI crate dependencies.** Depend only on `kratu`.
  - **Zero non-test panics:** Never use `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unreachable!()` outside `#[cfg(test)]` and `tests/`.
- **Templates:** Generated `Cargo.toml` manifests MUST keep `default-features = false` on `bevy`, never depend on `bevy_egui`, and generate `.kratu` scripts that pass `kratu-fmt --check`, `kratu-lint --deny-warnings`, and `kratu-transpile --check --deny-warnings`.
