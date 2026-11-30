#!/usr/bin/env bash
# Uninstaller for Orchest Computing (macOS & Linux)
set -euo pipefail

PATH_CONFIG_FILE="$HOME/.orchest_path"
if [ -n "${ORCHEST_HOME:-}" ]; then
  :
elif [ -f "$PATH_CONFIG_FILE" ]; then
  ORCHEST_HOME="$(cat "$PATH_CONFIG_FILE" | tr -d '\r\n')"
else
  ORCHEST_HOME="$HOME/.orchest"
fi
BIN_DIR="$HOME/.local/bin"

cd /tmp || true

echo "========================================================================"
echo "  Orchest Computing - Uninstaller (macOS / Linux)"
echo "========================================================================"

echo "[1/4] Stopping any running Orchest processes..."
pkill -f "apps/orchest.py" >/dev/null 2>&1 || true
pkill -f "apps/worker_node.py" >/dev/null 2>&1 || true
pkill -f "$ORCHEST_HOME/bin/cloudflared" >/dev/null 2>&1 || true

echo "[2/4] Removing Desktop shortcuts..."
rm -rf "$HOME/Desktop/Orchest Computing.app"
rm -f "$HOME/Desktop/Orchest-Computing.desktop"

echo "[3/4] Removing CLI launchers..."
rm -f "$BIN_DIR/orchest-host" "$BIN_DIR/orchest-worker" "$BIN_DIR/orchest-uninstall"

echo "[4/4] Removing Orchest installation directory ($ORCHEST_HOME)..."
rm -rf "$ORCHEST_HOME" "$PATH_CONFIG_FILE"

echo ""
echo "========================================================================"
echo "  Orchest Computing has been completely uninstalled."
echo "========================================================================"

