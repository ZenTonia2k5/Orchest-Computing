"""
Lightweight native launcher compiled into `Orchest-Computing-Windows.exe` (via PyInstaller).
Zero heavy ML dependencies are bundled in the .exe itself (~8 MB download):
  - On first launch: runs the Smart Installer to set up ~/.orchest/venv (CUDA/CPU) + Desktop icon.
  - On every launch: starts Orchest Host & opens http://localhost:8000.
"""

import os
import socket
import subprocess
import sys
import urllib.request
import webbrowser

INSTALL_PS1_URL = "https://raw.githubusercontent.com/ZenTonia2k5/Orchest-Computing/main/install.ps1"
INSTALL_SH_URL = "https://raw.githubusercontent.com/ZenTonia2k5/Orchest-Computing/main/install.sh"


def _port_open(port: int = 8000) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _is_env_ready(py_exe: str, app_oc: str, orchest_home: str) -> bool:
    marker = os.path.join(orchest_home, ".install_complete")
    if not os.path.isfile(py_exe) or not os.path.isdir(app_oc) or not os.path.isfile(marker):
        return False
    try:
        res = subprocess.run(
            [py_exe, "-c", "import uvicorn, fastapi, torch, transformers"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def _resolve_orchest_home() -> str:
    env_home = os.environ.get("ORCHEST_HOME", "").strip()
    if env_home:
        return env_home
    # Portable mode: if this .exe sits inside an existing Orchest install folder, use it directly
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        if os.path.isdir(os.path.join(exe_dir, "app", "OC")) or os.path.isfile(os.path.join(exe_dir, ".install_complete")):
            return exe_dir
    home = os.path.expanduser("~")
    path_cfg = os.path.join(home, ".orchest_path")
    if os.path.isfile(path_cfg):
        try:
            saved = open(path_cfg, "r", encoding="utf-8").read().strip()
            if saved:
                return saved
        except Exception:
            pass
    return os.path.join(home, ".orchest")


def main() -> None:
    if _port_open(8000):
        webbrowser.open("http://localhost:8000")
        return

    home = os.path.expanduser("~")
    orchest_home = _resolve_orchest_home()
    app_oc = os.path.join(orchest_home, "app", "OC")

    if sys.platform == "win32":
        py_exe = os.path.join(orchest_home, "venv", "Scripts", "python.exe")
        if not _is_env_ready(py_exe, app_oc, orchest_home):
            print("================================================================")
            print("  Orchest Computing - Setup / Repairing incomplete installation")
            print("================================================================")
            ps_script = os.path.join(os.environ.get("TEMP", home), "orchest_install.ps1")
            urllib.request.urlretrieve(INSTALL_PS1_URL, ps_script)
            env = os.environ.copy()
            if getattr(sys, "frozen", False):
                env["ORCHEST_LAUNCHER_EXE"] = sys.executable
            subprocess.check_call(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_script],
                env=env,
            )
            orchest_home = _resolve_orchest_home()
            app_oc = os.path.join(orchest_home, "app", "OC")
            py_exe = os.path.join(orchest_home, "venv", "Scripts", "python.exe")
        os.chdir(app_oc)
        rc = subprocess.call([py_exe, os.path.join("apps", "orchest.py")])
        if rc != 0:
            raise RuntimeError(f"Orchest exited with code {rc}")
    else:
        py_exe = os.path.join(orchest_home, "venv", "bin", "python")
        if not _is_env_ready(py_exe, app_oc, orchest_home):
            print("Setup / Repairing incomplete installation...")
            sh_script = "/tmp/orchest_install.sh"
            urllib.request.urlretrieve(INSTALL_SH_URL, sh_script)
            subprocess.check_call(["bash", sh_script])
            orchest_home = _resolve_orchest_home()
            app_oc = os.path.join(orchest_home, "app", "OC")
            py_exe = os.path.join(orchest_home, "venv", "bin", "python")
        os.chdir(app_oc)
        rc = subprocess.call([py_exe, os.path.join("apps", "orchest.py")])
        if rc != 0:
            raise RuntimeError(f"Orchest exited with code {rc}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[Orchest] Error: {exc}")
        if sys.platform == "win32":
            input("Press Enter to exit...")
        sys.exit(1)

