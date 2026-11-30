#!/usr/bin/env bash
set -euo pipefail

# Main-branch-only per-commit benchmark, test, and coverage reporter for Kalpa.
# On non-`main` branches this exits 0 immediately unless `--force` is supplied,
# so development workflows on feature branches are never stalled.

usage() {
    cat <<'EOF'
Usage: scripts/bench-report.sh [OPTIONS]

Options:
  --commit <rev>     Commit to report on (default: HEAD)
  --crate <name>     Benchmark/test only the named crate (repeatable)
  --all              Benchmark/test all 8 workspace crates
  --quick            Use fast Criterion settings (1s warmup, 2s measure, 20 samples)
  --with-cov         Run cargo-llvm-cov --summary-only when installed
  --force            Bypass the `main`-branch guard for manual runs
  -h, --help         Show this help message
EOF
}

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

COMMIT_REV="HEAD"
RUN_ALL=0
QUICK=0
WITH_COV=0
FORCE=0
REQUESTED_CRATES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit)
            COMMIT_REV="${2:?missing value for --commit}"
            shift 2
            ;;
        --crate)
            REQUESTED_CRATES+=("${2:?missing value for --crate}")
            shift 2
            ;;
        --all)
            RUN_ALL=1
            shift
            ;;
        --quick)
            QUICK=1
            shift
            ;;
        --with-cov)
            WITH_COV=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[bench-report] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" != "main" && "$FORCE" -ne 1 ]]; then
    echo "[bench-report] On branch '$BRANCH' (not main) — skipping automatic benchmarks so dev workflow never stalls."
    exit 0
fi

ALL_CRATES=(
    kalpa_abi
    kalpa_sync
    kalpa_avian3d
    kalpa_runtime
    kratu
    kratu_lsp
    kalpa_cli
    sandbox
)

TARGET_CRATES=()
if [[ "$RUN_ALL" -eq 1 ]]; then
    TARGET_CRATES=("${ALL_CRATES[@]}")
elif [[ ${#REQUESTED_CRATES[@]} -gt 0 ]]; then
    TARGET_CRATES=("${REQUESTED_CRATES[@]}")
else
    CHANGED_FILES="$(git diff-tree --no-commit-id --name-only -r "$COMMIT_REV" 2>/dev/null || true)"
    for crate in "${ALL_CRATES[@]}"; do
        if [[ "$crate" == "sandbox" ]]; then
            if echo "$CHANGED_FILES" | grep -q '^examples/sandbox/'; then
                TARGET_CRATES+=("$crate")
            fi
        else
            if echo "$CHANGED_FILES" | grep -q "^crates/${crate}/"; then
                TARGET_CRATES+=("$crate")
            fi
        fi
    done
    if [[ ${#TARGET_CRATES[@]} -eq 0 ]]; then
        echo "[bench-report] No workspace crates changed in ${COMMIT_REV} — skipping benchmarks."
        exit 0
    fi
fi

SHORT_SHA="$(git rev-parse --short "$COMMIT_REV")"
FULL_SHA="$(git rev-parse "$COMMIT_REV")"
COMMIT_TITLE="$(git log -1 --format=%s "$COMMIT_REV")"
COMMIT_DATE="$(git log -1 --format=%cI "$COMMIT_REV")"
REPORT_PATH="docs/benchmarks/README.md"
mkdir -p "$(dirname "$REPORT_PATH")"

CRIT_ARGS=()
if [[ "$QUICK" -eq 1 ]]; then
    CRIT_ARGS=(-- --warm-up-time 1 --measurement-time 2 --sample-size 20)
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kalpa_bench_XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

crate_test_cmd() {
    case "$1" in
        kalpa_sync)
            echo "cargo test -p kalpa_sync --all-features"
            ;;
        kalpa_runtime)
            echo "cargo test -p kalpa_runtime --features kratu-jit,signed-mods"
            ;;
        sandbox)
            echo "cargo test -p sandbox --features kratu-jit"
            ;;
        *)
            echo "cargo test -p $1"
            ;;
    esac
}

crate_bench_cmds() {
    case "$1" in
        kalpa_abi)
            echo "cargo bench -p kalpa_abi --bench abi_wire"
            ;;
        kalpa_sync)
            echo "cargo bench -p kalpa_sync --all-features --bench sync_pipeline"
            ;;
        kalpa_avian3d)
            echo "cargo bench -p kalpa_avian3d --bench physics_sync"
            ;;
        kalpa_runtime)
            echo "cargo bench -p kalpa_runtime --bench mod_heap"
            echo "cargo bench -p kalpa_runtime --features kratu-jit --bench runtime_kpis"
            echo "cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit"
            echo "cargo bench -p kalpa_runtime --features kratu-jit,signed-mods --bench runtime_subsystems"
            ;;
        kratu)
            echo "cargo bench -p kratu --bench kratu_pipeline"
            echo "cargo bench -p kratu --bench kratu_subsystems"
            ;;
        kratu_lsp)
            echo "cargo bench -p kratu_lsp --bench lsp_latency"
            ;;
        kalpa_cli)
            echo "cargo bench -p kalpa_cli --bench cli_ops"
            ;;
        sandbox)
            echo "cargo bench -p sandbox --features kratu-jit --bench sandbox_games"
            ;;
    esac
}

crate_cov_cmd() {
    case "$1" in
        kalpa_sync)
            echo "cargo llvm-cov -p kalpa_sync --all-features --no-clean --summary-only"
            ;;
        kalpa_runtime)
            echo "cargo llvm-cov -p kalpa_runtime --features kratu-jit,signed-mods --no-clean --summary-only"
            ;;
        sandbox)
            echo "cargo llvm-cov -p sandbox --features kratu-jit --no-clean --summary-only"
            ;;
        *)
            echo "cargo llvm-cov -p $1 --no-clean --summary-only"
            ;;
    esac
}

{
    echo "# Commit Benchmark & Coverage Report: \`${SHORT_SHA}\`"
    echo
    echo "- **Commit:** \`${FULL_SHA}\`"
    echo "- **Title:** ${COMMIT_TITLE}"
    echo "- **Branch:** \`${BRANCH}\`"
    echo "- **Committed At:** ${COMMIT_DATE}"
    echo "- **Crates Evaluated:** ${TARGET_CRATES[*]}"
    echo
    echo "## Changed Files"
    echo
    echo '```text'
    git diff-tree --no-commit-id --stat -r "$COMMIT_REV"
    echo '```'
    echo
    echo "## Crate Results"
    echo
} > "$REPORT_PATH"

for crate in "${TARGET_CRATES[@]}"; do
    echo "[bench-report] Evaluating crate: $crate"
    TEST_CMD="$(crate_test_cmd "$crate")"
    TEST_LOG="${TMP_DIR}/${crate}_test.log"
    if bash -c "$TEST_CMD" > "$TEST_LOG" 2>&1; then
        TEST_STATUS="PASS"
    else
        TEST_STATUS="FAIL"
    fi

    {
        echo "### \`${crate}\`"
        echo
        echo "- **Test Command:** \`${TEST_CMD}\` (${TEST_STATUS})"
        echo '```text'
        grep -E 'running [0-9]+ tests|test result:' "$TEST_LOG" || tail -n 20 "$TEST_LOG"
        echo '```'
        echo
    } >> "$REPORT_PATH"

    if [[ "$WITH_COV" -eq 1 ]] && command -v cargo-llvm-cov >/dev/null 2>&1; then
        COV_CMD="$(crate_cov_cmd "$crate")"
        COV_LOG="${TMP_DIR}/${crate}_cov.log"
        if bash -c "$COV_CMD" > "$COV_LOG" 2>&1; then
            {
                echo "- **Coverage Summary (\`${COV_CMD}\`):**"
                echo '```text'
                awk '/^Filename/{flag=1} flag{print}' "$COV_LOG"
                echo '```'
                echo
            } >> "$REPORT_PATH"
        else
            {
                echo "- **Coverage Summary:** skipped or failed (\`${COV_CMD}\`)"
                echo
            } >> "$REPORT_PATH"
        fi
    fi

    BENCH_LIST="$(crate_bench_cmds "$crate")"
    while IFS= read -r bcmd; do
        [[ -z "$bcmd" ]] && continue
        BENCH_LOG="${TMP_DIR}/${crate}_$(echo "$bcmd" | tr ' /' '__').log"
        FULL_BCMD="$bcmd"
        if [[ "$crate" != "kalpa_abi" && "$QUICK" -eq 1 ]]; then
            FULL_BCMD="${bcmd} ${CRIT_ARGS[*]}"
        fi
        if bash -c "$FULL_BCMD" > "$BENCH_LOG" 2>&1; then
            BSTATUS="PASS"
        else
            BSTATUS="FAIL"
        fi
        {
            echo "- **Benchmark (\`${FULL_BCMD}\` — ${BSTATUS}):**"
            echo '```text'
            if [[ "$crate" == "kalpa_abi" ]]; then
                grep -E '^(bench|---|===|  )' "$BENCH_LOG" || tail -n 40 "$BENCH_LOG"
            else
                grep -E 'time:|thrpt:|change:|Performance' "$BENCH_LOG" || tail -n 40 "$BENCH_LOG"
            fi
            echo '```'
            echo
        } >> "$REPORT_PATH"
    done <<< "$BENCH_LIST"
done

echo "[bench-report] Wrote ${REPORT_PATH}"
