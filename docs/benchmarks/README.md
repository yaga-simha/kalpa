# Kalpa Benchmark & Coverage Reports (`main`-Only Automation)

Automatic per-commit benchmarking and report generation is scoped **exclusively to the `main` branch** so feature development on topic branches is never stalled by Criterion runs.

## Branching & Hook Workflow

1. **Develop new features on a dedicated branch** (for example `git checkout -b feat/my-feature`).
   - On any branch other than `main`, both `.githooks/post-commit` and `scripts/bench-report.sh` exit `0` immediately (`< 1 ms`).
2. **Merge/land onto `main`** when ready:
   - Run `scripts/install-git-hooks.sh` once to enable `.githooks/`.
   - Commits or merges landing on `main` automatically run `scripts/bench-report.sh --commit HEAD --quick` for the crates touched by that commit and write a report under `docs/benchmarks/commits/`.
   - Set `KALPA_AUTO_BENCH=0` to temporarily skip hook execution on `main`, or pass `--force` to `scripts/bench-report.sh` to benchmark manually on another branch.

## Manual Commands

```bash
# Benchmark and generate a report for HEAD on main (touched crates only)
./scripts/bench-report.sh

# Full 8-crate benchmark + llvm-cov summary on main
./scripts/bench-report.sh --all --with-cov

# Benchmark a single crate manually on any branch
./scripts/bench-report.sh --crate kratu --force
```

## Commit Report Index

*(Populated on `main` after landing the 8-crate test & benchmark coverage commits.)*
