#!/usr/bin/env bash
# =============================================================================
# Kalpa / Kratu Common Installer for Zed (macOS & Linux)
# =============================================================================
# Installs:
#   1. Kalpa & Kratu CLI tools onto $CARGO_HOME/bin (default ~/.cargo/bin):
#        - kalpa           (Kalpa project bootstrap & workflow CLI)
#        - kratu-fmt       (Kratu formatter)
#        - kratu-lint      (Kratu Clippy-style linter)
#        - kratu-transpile (Kratu -> Bevy 0.20.1 Rust transpiler)
#        - kratu-lsp       (Kratu Language Server for Zed)
#   2. Zed extension (`kratu`: wasm32-wasip2 Wasm component, Tree-sitter grammar, queries)
#   3. Zed `settings.json` configuration for Kratu (`kratu-fmt` formatter +
#      `kratu-lsp` binary path), preserving existing settings and comments.
#
# Usage:
#   ./scripts/install-zed.sh [--skip-binaries] [--skip-extension] [--skip-settings]
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKIP_BINARIES=0
SKIP_EXTENSION=0
SKIP_SETTINGS=0

usage() {
    cat <<'EOF'
Usage: ./scripts/install-zed.sh [OPTIONS]

Installs kalpa, kratu-fmt, kratu-lint, kratu-transpile, kratu-lsp, the Kratu Zed
extension, and Zed settings.json configuration.

OPTIONS:
    --skip-binaries     Skip building/installing Cargo binaries
    --skip-extension    Skip building/installing the Zed Wasm extension
    --skip-settings     Skip updating ~/.config/zed/settings.json
    -h, --help          Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-binaries)  SKIP_BINARIES=1 ;;
        --skip-extension) SKIP_EXTENSION=1 ;;
        --skip-settings)  SKIP_SETTINGS=1 ;;
        -h|--help)        usage; exit 0 ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

CARGO_BIN_DIR="${CARGO_HOME:-$HOME/.cargo}/bin"

case "$(uname -s)" in
    Darwin)
        ZED_EXT_BASE="$HOME/Library/Application Support/Zed/extensions/installed"
        ;;
    Linux)
        ZED_EXT_BASE="${XDG_DATA_HOME:-$HOME/.local/share}/zed/extensions/installed"
        ;;
    *)
        echo "error: unsupported OS '$(uname -s)' (expected Darwin or Linux)" >&2
        exit 1
        ;;
esac

ZED_EXT_DIR="${ZED_EXT_BASE}/kratu"
ZED_CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/zed"
ZED_SETTINGS="${ZED_CONFIG_DIR}/settings.json"

# -----------------------------------------------------------------------------
# 1. Install Kalpa & Kratu CLI binaries (kalpa, kratu-fmt, kratu-lint, kratu-transpile, kratu-lsp)
# -----------------------------------------------------------------------------
if [[ "$SKIP_BINARIES" -eq 0 ]]; then
    echo "==> Installing Kalpa & Kratu binaries into ${CARGO_BIN_DIR}..."
    cargo install --path "${REPO_ROOT}/crates/kalpa_cli" --bin kalpa --force --locked
    cargo install --path "${REPO_ROOT}/crates/kratu" --bin kratu-fmt --bin kratu-lint --bin kratu-transpile --force --locked
    cargo install --path "${REPO_ROOT}/crates/kratu_lsp" --bin kratu-lsp --force --locked
    echo "    Installed: kalpa, kratu-fmt, kratu-lint, kratu-transpile, kratu-lsp"
fi

# -----------------------------------------------------------------------------
# 2. Build & install Zed extension (`editors/zed` + `editors/tree-sitter-kratu`)
# -----------------------------------------------------------------------------
if [[ "$SKIP_EXTENSION" -eq 0 ]]; then
    echo "==> Installing Kratu Zed extension into ${ZED_EXT_DIR}..."
    mkdir -p "${ZED_EXT_DIR}/grammars" "${ZED_EXT_DIR}/languages/kratu"

    WASM_OUT="${REPO_ROOT}/editors/zed/target/wasm32-wasip2/release/zed_kratu.wasm"
    if rustup target list --installed 2>/dev/null | grep -q '^wasm32-wasip2$'; then
        echo "    Building editors/zed (wasm32-wasip2 component)..."
        cargo build --release --target wasm32-wasip2 --manifest-path "${REPO_ROOT}/editors/zed/Cargo.toml"
        cp "${WASM_OUT}" "${ZED_EXT_DIR}/extension.wasm"
    elif [[ -f "${WASM_OUT}" ]]; then
        echo "    Using existing ${WASM_OUT} (wasm32-wasip2 target not installed)"
        cp "${WASM_OUT}" "${ZED_EXT_DIR}/extension.wasm"
    else
        echo "error: wasm32-wasip2 target not installed and no prebuilt component zed_kratu.wasm found." >&2
        echo "       Run: rustup target add wasm32-wasip2 && ./scripts/install-zed.sh --skip-binaries" >&2
        exit 1
    fi

    WASM_MAGIC="$(od -An -tx1 -N8 "${ZED_EXT_DIR}/extension.wasm" | tr -d ' \n')"
    if [[ "${WASM_MAGIC}" != "0061736d0d000100" ]]; then
        echo "error: ${ZED_EXT_DIR}/extension.wasm is not a valid WebAssembly Component (magic=${WASM_MAGIC}, expected 0061736d0d000100)" >&2
        exit 1
    fi

    cp "${REPO_ROOT}/editors/zed/extension.toml" "${ZED_EXT_DIR}/extension.toml"
    cp -R "${REPO_ROOT}/editors/zed/languages/kratu/." "${ZED_EXT_DIR}/languages/kratu/"

    if [[ -f "${REPO_ROOT}/editors/tree-sitter-kratu/kratu.wasm" ]]; then
        cp "${REPO_ROOT}/editors/tree-sitter-kratu/kratu.wasm" "${ZED_EXT_DIR}/grammars/kratu.wasm"
    else
        echo "warning: editors/tree-sitter-kratu/kratu.wasm not found; syntax highlighting grammar skipped." >&2
    fi
    echo "    Zed extension files installed."
fi

# -----------------------------------------------------------------------------
# 3. Configure Zed settings.json for Kratu (kratu-fmt + kratu-lsp)
# -----------------------------------------------------------------------------
if [[ "$SKIP_SETTINGS" -eq 0 ]]; then
    echo "==> Configuring ${ZED_SETTINGS} for Kratu..."
    mkdir -p "${ZED_CONFIG_DIR}"

    KRATU_LSP_BIN="${CARGO_BIN_DIR}/kratu-lsp"
    KRATU_FMT_BIN="${CARGO_BIN_DIR}/kratu-fmt"

    if [[ ! -f "${ZED_SETTINGS}" ]]; then
        cat > "${ZED_SETTINGS}" <<EOF
{
  "languages": {
    "Kratu": {
      "format_on_save": "on",
      "formatter": {
        "external": {
          "command": "${KRATU_FMT_BIN}",
          "arguments": ["--stdout", "-"]
        }
      }
    }
  },
  "lsp": {
    "kratu-lsp": {
      "binary": {
        "path": "${KRATU_LSP_BIN}"
      }
    }
  }
}
EOF
        echo "    Created ${ZED_SETTINGS}"
    else
        cp "${ZED_SETTINGS}" "${ZED_SETTINGS}.kratu.bak"
        python3 - "${ZED_SETTINGS}" "${KRATU_FMT_BIN}" "${KRATU_LSP_BIN}" <<'PY'
import re
import sys

settings_path, fmt_bin, lsp_bin = sys.argv[1], sys.argv[2], sys.argv[3]
with open(settings_path, "r", encoding="utf-8") as f:
    text = f.read()

changed = False

def insert_top_level(src: str, block: str) -> str:
    idx = src.rfind("}")
    if idx == -1:
        return src
    before = src[:idx].rstrip()
    prefix = "" if before.endswith((",", "{")) else ","
    sep = "\n" if not before.endswith("\n") else ""
    return before + prefix + sep + block + src[idx:]

if '"Kratu"' not in text:
    if re.search(r'"languages"\s*:\s*\{', text):
        kratu_entry = (
            '\n    "Kratu": {\n'
            '      "format_on_save": "on",\n'
            '      "formatter": {\n'
            '        "external": {\n'
            f'          "command": "{fmt_bin}",\n'
            '          "arguments": ["--stdout", "-"],\n'
            '        },\n'
            '      },\n'
            '    },'
        )
        text = re.sub(r'("languages"\s*:\s*\{)', r'\1' + kratu_entry, text, count=1)
    else:
        kratu_lang_block = (
            '  "languages": {\n'
            '    "Kratu": {\n'
            '      "format_on_save": "on",\n'
            '      "formatter": {\n'
            '        "external": {\n'
            f'          "command": "{fmt_bin}",\n'
            '          "arguments": ["--stdout", "-"],\n'
            '        },\n'
            '      },\n'
            '    },\n'
            '  },\n'
        )
        text = insert_top_level(text, kratu_lang_block)
    changed = True

if '"kratu-lsp"' not in text:
    if re.search(r'"lsp"\s*:\s*\{', text):
        lsp_entry = (
            '\n    "kratu-lsp": {\n'
            '      "binary": {\n'
            f'        "path": "{lsp_bin}",\n'
            '      },\n'
            '    },'
        )
        text = re.sub(r'("lsp"\s*:\s*\{)', r'\1' + lsp_entry, text, count=1)
    else:
        lsp_block = (
            '  "lsp": {\n'
            '    "kratu-lsp": {\n'
            '      "binary": {\n'
            f'        "path": "{lsp_bin}",\n'
            '      },\n'
            '    },\n'
            '  },\n'
        )
        text = insert_top_level(text, lsp_block)
    changed = True

if changed:
    with open(settings_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"    Updated {settings_path} (backup saved to {settings_path}.kratu.bak)")
else:
    print(f"    {settings_path} already configured for Kratu.")
PY
    fi
fi

echo ""
echo "==> Done! Verify your installation:"
echo "    kalpa --version"
echo "    kratu-fmt --version"
echo "    kratu-lint --version"
echo "    kratu-transpile --version"
echo "    which kratu-lsp"
echo "    Restart Zed (or run 'zed: reload extensions') to pick up updates."
