#!/usr/bin/env bash
# Smart Installer & Portable Launcher for Orchest Computing (macOS, Linux, GCP/Cloud VMs)
set -euo pipefail

PATH_CONFIG_FILE="$HOME/.orchest_path"
DEFAULT_HOME="$HOME/.orchest"
if [ -n "${ORCHEST_HOME:-}" ]; then
  DEFAULT_HOME="$ORCHEST_HOME"
elif [ -f "$PATH_CONFIG_FILE" ]; then
  DEFAULT_HOME="$(cat "$PATH_CONFIG_FILE" | tr -d '\r\n')"
fi

echo "========================================================================"
echo "  Orchest Computing - Smart Installer (macOS / Linux / Cloud VM)"
echo "========================================================================"

if [ -z "${ORCHEST_HOME:-}" ] && [ -z "${ORCHEST_NONINTERACTIVE:-}" ] && [ -t 0 ] && [ ! -d "$DEFAULT_HOME/app/OC" ] && [ ! -f "$DEFAULT_HOME/.install_complete" ]; then
  CHOSEN_DIR=""
  if [ "$(uname -s)" = "Darwin" ] && command -v osascript >/dev/null 2>&1; then
    echo "Opening folder picker dialog (or cancel to enter path in terminal)..."
    PARENT_DEF="$(dirname "$DEFAULT_HOME")"
    [ -d "$PARENT_DEF" ] || PARENT_DEF="$HOME"
    CHOSEN_DIR="$(osascript -e "try" -e "POSIX path of (choose folder with prompt \"Select Orchest Computing install folder\" default location POSIX file \"$PARENT_DEF\")" -e "on error" -e "\"\"" -e "end try" 2>/dev/null || true)"
    CHOSEN_DIR="${CHOSEN_DIR%/}"
  fi
  if [ -z "$CHOSEN_DIR" ]; then
    read -r -p "Install directory [Press Enter for default: $DEFAULT_HOME]: " CHOSEN_DIR
  fi
  ORCHEST_HOME="${CHOSEN_DIR:-$DEFAULT_HOME}"
else
  ORCHEST_HOME="$DEFAULT_HOME"
fi

printf '%s' "$ORCHEST_HOME" > "$PATH_CONFIG_FILE"
echo "Installing into: $ORCHEST_HOME"

APP_DIR="$ORCHEST_HOME/app"
VENV_DIR="$ORCHEST_HOME/venv"
BIN_DIR="$HOME/.local/bin"
REPO_URL="${ORCHEST_REPO_URL:-https://github.com/ZenTonia2k5/Orchest-Computing.git}"

mkdir -p "$ORCHEST_HOME" "$BIN_DIR"
rm -f "$ORCHEST_HOME/.install_complete"

# 1. Install uv if not present
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] Installing uv (fast Python & package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
else
  echo "[1/4] uv found: $(command -v uv)"
fi

# 2. Fetch or update Orchest Computing source
if [ -d "$APP_DIR/.git" ]; then
  echo "[2/4] Updating existing Orchest source in $APP_DIR..."
  git -C "$APP_DIR" pull --ff-only || true
else
  echo "[2/4] Cloning Orchest Computing into $APP_DIR..."
  rm -rf "$APP_DIR"
  git clone --depth 1 "$REPO_URL" "$APP_DIR"
fi

# 3. Create isolated Python 3.11/3.12 venv and install dependencies
echo "[3/4] Setting up virtual environment at $VENV_DIR..."
if [ ! -d "$VENV_DIR" ]; then
  uv venv "$VENV_DIR" --python 3.12 || uv venv "$VENV_DIR"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "      NVIDIA GPU detected — installing PyTorch with CUDA support..."
  uv pip install --python "$VENV_DIR/bin/python" "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cu124
fi

uv pip install --python "$VENV_DIR/bin/python" -r "$APP_DIR/OC/requirements.txt"

# 4. Create convenient portable + global launchers
LOCAL_BIN="$ORCHEST_HOME/bin"
mkdir -p "$LOCAL_BIN"
echo "[4/4] Creating portable launchers in $LOCAL_BIN and $BIN_DIR..."

cat > "$LOCAL_BIN/orchest-host" <<'EOF'
#!/usr/bin/env bash
# Resolve symlinks (e.g. ~/.local/bin/orchest-host -> $ORCHEST_HOME/bin/orchest-host)
SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  case "$SOURCE" in /*) ;; *) SOURCE="$DIR/$SOURCE" ;; esac
done
ORCHEST_HOME="$(cd -P "$(dirname "$SOURCE")/.." && pwd)"
cd "$ORCHEST_HOME/app/OC" || { echo "Orchest not found at $ORCHEST_HOME/app/OC - rerun install.sh" >&2; exit 1; }
exec "$ORCHEST_HOME/venv/bin/python" apps/orchest.py "$@"
EOF
chmod +x "$LOCAL_BIN/orchest-host"

cat > "$LOCAL_BIN/orchest-worker" <<'EOF'
#!/usr/bin/env bash
# Resolve symlinks (e.g. ~/.local/bin/orchest-host -> $ORCHEST_HOME/bin/orchest-host)
SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  case "$SOURCE" in /*) ;; *) SOURCE="$DIR/$SOURCE" ;; esac
done
ORCHEST_HOME="$(cd -P "$(dirname "$SOURCE")/.." && pwd)"
cd "$ORCHEST_HOME/app/OC" || { echo "Orchest not found at $ORCHEST_HOME/app/OC - rerun install.sh" >&2; exit 1; }
exec "$ORCHEST_HOME/venv/bin/python" apps/worker_node.py "$@"
EOF
chmod +x "$LOCAL_BIN/orchest-worker"

cat > "$LOCAL_BIN/orchest-uninstall" <<'EOF'
#!/usr/bin/env bash
# Resolve symlinks (e.g. ~/.local/bin/orchest-host -> $ORCHEST_HOME/bin/orchest-host)
SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  case "$SOURCE" in /*) ;; *) SOURCE="$DIR/$SOURCE" ;; esac
done
ORCHEST_HOME="$(cd -P "$(dirname "$SOURCE")/.." && pwd)"
exec bash "$ORCHEST_HOME/app/uninstall.sh" "$@"
EOF
chmod +x "$LOCAL_BIN/orchest-uninstall"

ln -sf "$LOCAL_BIN/orchest-host" "$BIN_DIR/orchest-host"
ln -sf "$LOCAL_BIN/orchest-worker" "$BIN_DIR/orchest-worker"
ln -sf "$LOCAL_BIN/orchest-uninstall" "$BIN_DIR/orchest-uninstall"

# 5. Create Desktop Application Icon
OS_NAME="$(uname -s)"
ICON_PNG="$ORCHEST_HOME/orchest_icon.png"
"$VENV_DIR/bin/python" "$APP_DIR/OC/scripts/make_app_icon.py" --png "$ICON_PNG" || true

if [ "$OS_NAME" = "Darwin" ] && [ -d "$HOME/Desktop" ]; then
  APP_BUNDLE="$HOME/Desktop/Orchest Computing.app"
  echo "[5/5] Creating macOS Desktop app at $APP_BUNDLE..."
  rm -rf "$APP_BUNDLE"
  mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

  cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Orchest Computing</string>
  <key>CFBundleDisplayName</key>
  <string>Orchest Computing</string>
  <key>CFBundleIdentifier</key>
  <string>com.hcmut.orchest-computing</string>
  <key>CFBundleVersion</key>
  <string>1.0.0</string>
  <key>CFBundleExecutable</key>
  <string>OrchestComputing</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
</dict>
</plist>
PLIST

  if [ -f "$ICON_PNG" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
    ICONSET_DIR="$ORCHEST_HOME/AppIcon.iconset"
    rm -rf "$ICONSET_DIR"
    mkdir -p "$ICONSET_DIR"
    sips -z 16 16     "$ICON_PNG" --out "$ICONSET_DIR/icon_16x16.png" >/dev/null 2>&1 || true
    sips -z 32 32     "$ICON_PNG" --out "$ICONSET_DIR/icon_16x16@2x.png" >/dev/null 2>&1 || true
    sips -z 32 32     "$ICON_PNG" --out "$ICONSET_DIR/icon_32x32.png" >/dev/null 2>&1 || true
    sips -z 64 64     "$ICON_PNG" --out "$ICONSET_DIR/icon_32x32@2x.png" >/dev/null 2>&1 || true
    sips -z 128 128   "$ICON_PNG" --out "$ICONSET_DIR/icon_128x128.png" >/dev/null 2>&1 || true
    sips -z 256 256   "$ICON_PNG" --out "$ICONSET_DIR/icon_128x128@2x.png" >/dev/null 2>&1 || true
    sips -z 256 256   "$ICON_PNG" --out "$ICONSET_DIR/icon_256x256.png" >/dev/null 2>&1 || true
    iconutil -c icns "$ICONSET_DIR" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns" >/dev/null 2>&1 || true
    rm -rf "$ICONSET_DIR"
  fi

  cat > "$APP_BUNDLE/Contents/MacOS/OrchestComputing" <<LAUNCHER
#!/usr/bin/env bash
if lsof -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  open "http://localhost:8000"
else
  osascript -e 'tell application "Terminal" to do script "$BIN_DIR/orchest-host"' -e 'tell application "Terminal" to activate'
fi
LAUNCHER
  chmod +x "$APP_BUNDLE/Contents/MacOS/OrchestComputing"
elif [ "$OS_NAME" = "Linux" ] && [ -d "$HOME/Desktop" ]; then
  DESKTOP_FILE="$HOME/Desktop/Orchest-Computing.desktop"
  echo "[5/5] Creating Linux Desktop shortcut at $DESKTOP_FILE..."
  cat > "$DESKTOP_FILE" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Orchest Computing
Comment=Distributed Edge Swarm MLOps Platform
Exec=$BIN_DIR/orchest-host
Icon=$ICON_PNG
Terminal=true
Categories=Development;Science;
DESKTOP
  chmod +x "$DESKTOP_FILE"
fi

touch "$ORCHEST_HOME/.install_complete"

echo ""
echo "========================================================================"
echo "  Installation Complete!"
echo "  - Desktop App:               Orchest Computing (on Desktop if GUI)"
echo "  - Run Host + Web Dashboard:  orchest-host"
echo "  - Run Worker Node:           orchest-worker --help"
echo "  (Ensure $BIN_DIR is in your PATH)"
echo "========================================================================"

