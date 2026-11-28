# Commit Benchmark & Coverage Report: `e14cda0`

- **Commit:** `e14cda0fc8bde33c845165f9db6517ada571e113`
- **Title:** `chore(bench): add main-branch-only per-commit benchmark and coverage report tooling`
- **Branch:** `main` (landed via fast-forward from `feat/test-bench-coverage`)
- **Committed At:** `2026-11-28T22:08:13+05:30`
- **Changed Files (5 files, +356 insertions):**
  - `.githooks/post-commit`
  - `.githooks/post-merge`
  - `docs/benchmarks/README.md`
  - `scripts/bench-report.sh`
  - `scripts/install-git-hooks.sh`

## Behavior & Verification

- **Branch guard check on `feat/test-bench-coverage`:**
  ```text
  $ bash scripts/bench-report.sh
  [bench-report] On branch 'feat/test-bench-coverage' (not main) — skipping automatic benchmarks so dev workflow never stalls.
  ```
  Exit code `0` in `< 5 ms`.
- **Hook installation (`scripts/install-git-hooks.sh`):**
  Configured `git config core.hooksPath .githooks`. Both `.githooks/post-commit` and `.githooks/post-merge`:
  1. Exit `0` immediately whenever `git rev-parse --abbrev-ref HEAD != "main"`.
  2. Exit `0` when `KALPA_AUTO_BENCH=0`.
  3. Exit `0` when the commit title begins with `docs(benchmarks):` to avoid recursive hook triggers when landing reports.
  4. Otherwise invoke `scripts/bench-report.sh --commit HEAD --quick` for only the crates touched by that commit.

## Coverage & Benchmarks

No Rust source or benchmark targets were modified in this commit.

## Reports & Suggestions
1. **Background/non-blocking option:** If a merge into `main` touches multiple Bevy crates (`kalpa_runtime` + `sandbox`), `--quick` Criterion runs still take ~1–3 minutes synchronously in `post-merge`. Consider adding a `--async` flag to `bench-report.sh` (or checking `KALPA_AUTO_BENCH_ASYNC=1`) if interactive `git merge` commits on `main` ever feel slow.
2. **Baseline comparison persistence:** `cargo bench` automatically retains Criterion baselines under `target/criterion/`. Archiving `target/criterion/` JSON estimates or passing `--save-baseline main` in CI would allow `bench-report.sh` to emit delta percentages automatically across commits.
3. **Hook portability:** Document `scripts/install-git-hooks.sh` in `CONTRIBUTING.md` so new contributors opt into `.githooks/` during repo setup.
