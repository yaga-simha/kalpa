# Kratu Compiler, Transpiler, Formatter & Linter (`kratu`)

`crates/kratu` is the **zero-Bevy, `#![forbid(unsafe_code)]`, zero-panic** compiler, standalone Rust transpiler, formatter, and static linter for the **Kratu (`.kratu`)** declarative Bevy-ECS scripting language.

It ships both:
- **`kratu` (library)**: Lossless `logos` + `rowan` CST parser, semantic analyzer, 4 ECS-native MIR optimization passes, in-memory `cranelift-jit` backend (`compile_jit`), Bevy `0.20.1` Rust code generator (`transpile_rust`), lossless CST formatter (`format_kratu`), and Clippy-style static linter (`lint_kratu`).
- **`kratu-transpile` (CLI binary)**: Compiles `.kratu` scripts directly into standalone, `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust `Plugin` modules—with **zero `kalpa_runtime`**, **zero `CmdBuf`**, **zero `unsafe`**, and **zero `bevy*` compile-time dependencies**.
- **`kratu-fmt` (CLI binary)**: Rustfmt-style lossless CST formatter for `.kratu` files, directories, and stdin (`-`), preserving comments and `@meta(...)` attributes verbatim.
- **`kratu-lint` (CLI binary)**: Clippy-style static linter combining Kratu's built-in semantic warnings (`W0101`–`W0104`) with code-quality and ECS-ergonomics lints (`W0201`–`W0210`).

---

## Table of Contents

1. [Build & Install Instructions](#build--install-instructions)
2. [CLI Reference (`kratu-transpile`)](#cli-reference-kratu-transpile)
3. [CLI Reference (`kratu-fmt`)](#cli-reference-kratu-fmt)
4. [CLI Reference (`kratu-lint`)](#cli-reference-kratu-lint)
5. [Transpilation Examples](#transpilation-examples)
6. [Suggestions & Best Practices](#suggestions--best-practices)
7. [Cautions & Limitations](#cautions--limitations)

---

## Build & Install Instructions

### Prerequisites

- **Rust toolchain:** Rust `1.97+` (`edition = "2024"`, pinned in [`rust-toolchain.toml`](../../rust-toolchain.toml)).
- **No Bevy build required:** `crates/kratu` has zero `bevy*` dependencies (`cargo tree -p kratu | grep -i bevy` is empty), so building `kratu-transpile` finishes in seconds.

### Run Directly from the Workspace

```bash
cargo run -p kratu --bin kratu-transpile -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu
```

### Build a Standalone Release Binary

```bash
cargo build --release -p kratu --bin kratu-transpile
# Binary output: target/release/kratu-transpile
```

### Install Locally onto `$PATH`

```bash
cargo install --path crates/kratu --bin kratu-transpile
```

### Run Compiler & CLI Tests / Lints

```bash
cargo test -p kratu
cargo clippy -p kratu --all-targets -- -D warnings
cargo fmt -p kratu -- --check
```

---

## CLI Reference (`kratu-transpile`)

```text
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
        --no-std-schema    Use empty HostSchema::default() instead of HostSchema::standard()
        --no-fmt           Skip running rustfmt on generated Rust output
    -h, --help             Print this help message and exit
    -V, --version          Print version information and exit

EXIT CODES:
    0    Success
    1    Parse, semantic, transpilation, --deny-warnings, or I/O error
    2    CLI usage error
```

---

## CLI Reference (`kratu-fmt`)

```bash
# Run directly from the workspace
cargo run -p kratu --bin kratu-fmt -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu
cargo run -p kratu --bin kratu-fmt -- --check examples/sandbox/assets/scripts/

# Build / install
cargo build --release -p kratu --bin kratu-fmt
cargo install --path crates/kratu --bin kratu-fmt
```

```text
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
```

---

## CLI Reference (`kratu-lint`)

```bash
# Run directly from the workspace
cargo run -p kratu --bin kratu-lint -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu
cargo run -p kratu --bin kratu-lint -- --deny-warnings examples/sandbox/assets/scripts/
cargo run -p kratu --bin kratu-lint -- --list-lints

# Build / install
cargo build --release -p kratu --bin kratu-lint
cargo install --path crates/kratu --bin kratu-lint
```

```text
USAGE:
    kratu-lint [OPTIONS] <INPUT>...

ARGS:
    <INPUT>...    One or more .kratu files, `-` for stdin, or directories (scanned recursively)

OPTIONS:
        --deny-warnings          Treat all warnings as fatal errors (exit 1)
    -D <LINT>                    Deny a lint or `warnings` (e.g. `-D warnings`, `-D W0201`)
        --allow <CODE|NAME>      Allow (suppress) a specific lint (repeatable)
        --warn <CODE|NAME>       Set a specific lint to warning level (repeatable)
        --deny <CODE|NAME>       Promote a specific lint to error level (repeatable)
        --no-std-schema          Use empty HostSchema::default() instead of HostSchema::standard()
        --list-lints             Print all lint codes, names, default levels, and descriptions
    -q, --quiet                  Suppress warning output on stderr (errors are still printed)
    -h, --help                   Print this help message and exit
    -V, --version                Print version information and exit

EXIT CODES:
    0    Success (no errors and no denied warnings)
    1    Parse/sema error, denied lint/warning, or I/O error
    2    CLI usage error
```

### Lint Rules (`W0101`–`W0104`, `W0201`–`W0210`)

| Code | Name | Default | Description |
| --- | --- | --- | --- |
| `W0101` | `script_length` | `warn` | Script exceeds 300 lines; consider splitting into smaller modules. |
| `W0102` | `unused_declaration` | `warn` | Declared local component, resource, struct, enum, or helper `fn` is never used. |
| `W0103` | `large_inline_array` | `warn` | Inline array or POD layout advisory. |
| `W0104` | `large_component` | `warn` | Dense component exceeds 64 bytes (1 cache line); consider `@sparse`. |
| `W0201` | `naming_convention` | `warn` | Types should be `PascalCase`, `sys`/`fn` should be `snake_case`, `const` should be `SCREAMING_SNAKE_CASE`. |
| `W0202` | `empty_system` | `warn` | `sys` or `on` observer body contains no statements. |
| `W0203` | `unscheduled_system` | `warn` | `sys` declared in module is not wired in any `schedule { ... }` block. |
| `W0204` | `redundant_par` | `warn` | `@par` attribute on a `sys` that has no parallel query. |
| `W0205` | `unused_extern` | `warn` | `extern` component, resource, message, event, or `fn` is never referenced. |
| `W0206` | `boolean_comparison` | `warn` | Comparing an expression directly to `true` or `false`. |
| `W0207` | `self_comparison` | `warn` | Comparing an identical expression to itself. |
| `W0208` | `missing_module_header` | `warn` | Script omits a `module foo::bar;` header. |
| `W0209` | `unnecessary_mut` | `warn` | `let mut` local variable is never mutated. |
| `W0210` | `dead_code_after_return` | `warn` | Unreachable statement after `return`, `break`, or `continue`. |

---

## Transpilation Examples

### 1. Pure-ECS Script -> Standalone Native Bevy Rust

Input (`spinner.kratu`):

```kratu
module demo::spinner;

extern resource FrameTime;
extern component Transform;

tag Spinner;

component SpinSpeed require(Transform) {
    rad_per_sec: f32 = 1.5,
}

@par
sys spin_entities(time: &FrameTime) {
    let dt = time.dt;
    query(tf: &mut Transform, s: &SpinSpeed)
        .with<Spinner>()
        .update(|c| {
            c.tf.translation.y += c.s.rad_per_sec * dt;
        });
}

schedule Update {
    spin_entities,
}
```

Command:

```bash
cargo run -q -p kratu --bin kratu-transpile -- spinner.kratu -o src/generated/spinner.rs
```

Generated Rust (`src/generated/spinner.rs`):

```rust
#![forbid(unsafe_code)]
#![allow(dead_code, missing_docs)]
use bevy::prelude::*;

#[derive(Component, Copy, Clone, Debug, Default)]
#[component(summary_tick)]
pub struct Spinner;

#[derive(Component, Copy, Clone, Debug)]
#[component(summary_tick)]
#[require(Transform)]
pub struct SpinSpeed {
    pub rad_per_sec: f32,
}
impl Default for SpinSpeed {
    fn default() -> Self {
        Self { rad_per_sec: 1.5 }
    }
}

pub fn spin_entities(
    time: Res<Time>,
    mut query: Query<(&mut Transform, &SpinSpeed), With<Spinner>>,
) {
    let dt: f32 = time.delta_secs();
    query.par_iter_mut().for_each(|(mut tf, s)| {
        tf.translation.y += s.rad_per_sec * dt;
    });
}

pub struct DemoSpinnerPlugin;
impl Plugin for DemoSpinnerPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, spin_entities);
    }
}
```

Notice that pure-ECS scripts emit **zero** `kalpa_sync`, `kalpa_abi`, or `kalpa_runtime` imports—only `bevy::prelude::*`.

### 2. Real Workspace Scripts, Batch Mode, Stdin, and CI Checks

```bash
# Transpile an ECS feature script (emits `use kalpa_sync::{KalpaSyncPlugin, ...};` + `kalpa_abi::InlineStr`)
cargo run -p kratu --bin kratu-transpile -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu -o generated/ecs_queries.rs

# Transpile the pure-ECS combat arena fixture to stdout
cargo run -p kratu --bin kratu-transpile -- examples/sandbox/tests/fixtures/arena.kratu

# Batch-transpile every *.kratu file in a directory into generated/<stem>.rs
cargo run -p kratu --bin kratu-transpile -- --out-dir generated examples/sandbox/assets/scripts/

# Validate in CI without emitting files, failing on any warning
cargo run -p kratu --bin kratu-transpile -- --check --deny-warnings examples/sandbox/tests/fixtures/arena.kratu

# Read from stdin (`-`) and write to stdout
cat spinner.kratu | cargo run -q -p kratu --bin kratu-transpile -- -
```

### 3. Wiring the Generated Plugin into a Bevy `0.20.1` App

Once generated (for example into `src/generated/spinner.rs`), mount the generated `Plugin` in your Bevy application:

```rust,ignore
mod generated {
    pub mod spinner;
}

use bevy::prelude::*;
use generated::spinner::DemoSpinnerPlugin;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, DemoSpinnerPlugin))
        .run();
}
```

- **Pure-ECS scripts** (like `spinner.kratu` and `examples/sandbox/tests/fixtures/arena.kratu`) require **only** `bevy = "0.20.1"` in your crate's `Cargo.toml`.
- **Rendering / named-entity scripts** (like `examples/sandbox/assets/scripts/features/01_ecs_queries.kratu`) that use `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, or `InlineStr` also require `kalpa_sync` and/or `kalpa_abi` in your `Cargo.toml`.

For automated compile-time graduation inside `build.rs` using the `kratu` library API, see [`examples/sandbox/build.rs`](../../examples/sandbox/build.rs).

---

## Suggestions & Best Practices

1. **Prototype in JIT, graduate with `kratu-transpile`:** Iterate rapidly with live hot-reload in `examples/sandbox` (`cranelift-jit`), then graduate stabilized gameplay modules to standalone native Rust with `kratu-transpile` for zero runtime/JIT overhead.
2. **Gate CI with `--check --deny-warnings`:** Catch script bloat and semantic warnings early in pull requests:
   - `W0101` warns when a `.kratu` script exceeds 300 lines (split large scripts into focused modules).
   - `W0104` warns when a dense component exceeds `64 B` (split cold asset/string fields out of hot components so parallel queries stay cache-friendly).
3. **Formatted with `rustfmt` by default:** `kratu::transpile_rust` and `kratu-transpile` automatically format generated output with `rustfmt --edition 2024` (falling back cleanly if `rustfmt` is not on `$PATH`). Pass `--no-fmt` on the CLI to skip invoking `rustfmt`.
4. **Use `--no-std-schema` for self-contained scripts:** Pass `--no-std-schema` if your script intentionally defines everything from scratch and you want to verify it has zero reliance on Kalpa's built-in `HostSchema::standard()`.
5. **Prefer `--out-dir` or `build.rs` for multi-script projects:** Keep generated files isolated in a dedicated directory (e.g., `src/generated/`) or `$OUT_DIR` so hand-written Rust and transpiled `.rs` modules never mix.

---

## Cautions & Limitations

1. **Targets Bevy `0.20.1` APIs:** Generated Rust relies on Bevy `0.20.1` constructs—including `#[component(summary_tick)]`, `#[relationship]` / `#[relationship_target]`, `#[derive(EntityEvent)]` / `On<E>`, `MessageReader` / `MessageWriter`, `NextState::set_if_different`, and `try_insert` / `try_remove` / `try_despawn`. Compiling generated output against older or newer Bevy major releases is not supported.
2. **Built-in `HostSchema::standard()` only on the CLI:** By default, `kratu-transpile` analyzes scripts against `kratu::HostSchema::standard()` (11 built-in components: `Transform`, `GlobalTransform`, `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, `EntityName`, `DespawnOnExit`, `ChildOf`; 3 resources: `FrameTime`, `InputSnapshot`, `TransformLayout`; 1 message: `AppExit`; and 1 extern fn: `math::quat_from_euler`). Custom `extern` host types/functions outside that set are not yet loadable via a CLI schema file—use the `kratu` Rust library API (`kratu::parse` -> `kratu::analyze(&parsed, &custom_schema)` -> `kratu::transpile_rust(&mir)`) if you need custom host bindings.
3. **Debug probes and gizmos are stripped:** `.probe(...)` stages and `debug::gizmo_*` calls are stripped from transpiled Rust output because `transpile_rust` targets release-grade graduation.
4. **Semantic parity, not bit-exact float lockstep:** Transpiled native Rust and Cranelift JIT guarantee behavioral/ECS parity, not bit-for-bit identical IEEE-754 floating-point rounding across LLVM optimization passes or target architectures.
5. **Avoid filename stem collisions with `--out-dir`:** `--out-dir <DIR>` writes each input to `<DIR>/<stem>.rs` (for example, `a/player.kratu` and `b/player.kratu` both map to `<DIR>/player.rs`). Keep input file stems distinct per `--out-dir` invocation or transpile colliding inputs individually with `-o <PATH>`.
6. **Intentional language boundaries:** Kratu forbids `while`, `loop`, and recursion (bounded `for` loops only) and statically rejects conflicting nested `.entity(...)` borrows (`E0201`), reading+sending the same `message M` in one `sys` (`E0201`), and `@par` systems that emit messages (`E0202`).
7. **Conditional `kalpa_sync` / `kalpa_abi` crate dependencies:** Generated code only imports `kalpa_sync` / `kalpa_abi` when rendering sync components or `InlineStr` are used; if your script uses those types, ensure your target Rust crate depends on `kalpa_sync` and `kalpa_abi` (not `kalpa_runtime`).

---

## Further Reading

- [`docs/TRANSPILER_AND_JIT.md`](../../docs/TRANSPILER_AND_JIT.md) — Deep dive into the lexer, `rowan` CST, semantic checks, 4 ECS MIR passes, Cranelift JIT, and Rust transpiler.
- [`KRATU_SPEC.md`](../../KRATU_SPEC.md) — Complete Kratu v0.1 language specification and EBNF grammar.
- [`crates/kratu/src/bin/kratu-transpile.rs`](src/bin/kratu-transpile.rs) — Standalone CLI implementation.
- [`crates/kratu/src/transpile/mod.rs`](src/transpile/mod.rs) — Bevy `0.20.1` Rust code generator.
