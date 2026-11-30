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


def main() -> None:
    if _port_open(8000):
        webbrowser.open("http://localhost:8000")
        return

    home = os.path.expanduser("~")
    orchest_home = os.environ.get("ORCHEST_HOME", os.path.join(home, ".orchest"))
    app_oc = os.path.join(orchest_home, "app", "OC")

    if sys.platform == "win32":
        py_exe = os.path.join(orchest_home, "venv", "Scripts", "python.exe")
        if not os.path.isfile(py_exe) or not os.path.isdir(app_oc):
            print("================================================================")
            print("  Orchest Computing - First-time Setup (downloading & configuring)")
            print("================================================================")
            ps_script = os.path.join(os.environ.get("TEMP", home), "orchest_install.ps1")
            urllib.request.urlretrieve(INSTALL_PS1_URL, ps_script)
            subprocess.check_call(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_script]
            )
        os.chdir(app_oc)
        subprocess.call([py_exe, os.path.join("apps", "orchest.py")])
    else:
        py_exe = os.path.join(orchest_home, "venv", "bin", "python")
        if not os.path.isfile(py_exe) or not os.path.isdir(app_oc):
            print("First-time Setup: installing Orchest Computing...")
            sh_script = "/tmp/orchest_install.sh"
            urllib.request.urlretrieve(INSTALL_SH_URL, sh_script)
            subprocess.check_call(["bash", sh_script])
        os.chdir(app_oc)
        subprocess.call([py_exe, os.path.join("apps", "orchest.py")])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[Orchest] Error: {exc}")
        if sys.platform == "win32":
            input("Press Enter to exit...")
        sys.exit(1)

