#!/usr/bin/env bash
set -euo pipefail

# Installs repository-managed git hooks (`.githooks/`).
# Hooks check `git rev-parse --abbrev-ref HEAD` first and exit 0 immediately on
# every non-`main` branch so feature development is never delayed.

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

chmod +x scripts/bench-report.sh .githooks/post-commit .githooks/post-merge scripts/install-git-hooks.sh
git config core.hooksPath .githooks

echo "Configured git core.hooksPath=.githooks"
echo "Automatic per-commit benchmarking will run ONLY on 'main' (skipped on all other branches)."
echo "Set KALPA_AUTO_BENCH=0 in your environment to temporarily mute hook execution on main."
