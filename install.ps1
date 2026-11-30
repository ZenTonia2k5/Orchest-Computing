# Smart Installer & Portable Launcher for Orchest Computing (Windows PowerShell)
$ErrorActionPreference = "Stop"

$OrchestHome = if ($env:ORCHEST_HOME) { $env:ORCHEST_HOME } else { Join-Path $env:USERPROFILE ".orchest" }
$AppDir = Join-Path $OrchestHome "app"
$VenvDir = Join-Path $OrchestHome "venv"
$BinDir = Join-Path $OrchestHome "bin"
$RepoUrl = if ($env:ORCHEST_REPO_URL) { $env:ORCHEST_REPO_URL } else { "https://github.com/ZenTonia2k5/Orchest-Computing.git" }

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  Orchest Computing — Smart Installer (Windows)" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path $OrchestHome, $BinDir | Out-Null

# 1. Install uv if not present
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] Installing uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
} else {
    Write-Host "[1/4] uv found."
}

# 2. Clone or update Orchest Computing
if (Test-Path (Join-Path $AppDir ".git")) {
    Write-Host "[2/4] Updating existing source in $AppDir..."
    git -C $AppDir pull --ff-only
} else {
    Write-Host "[2/4] Cloning Orchest Computing into $AppDir..."
    if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
    git clone --depth 1 $RepoUrl $AppDir
}

# 3. Create venv & install dependencies
Write-Host "[3/4] Setting up virtual environment at $VenvDir..."
if (-not (Test-Path $VenvDir)) {
    uv venv $VenvDir --python 3.12
}
$PyExe = Join-Path $VenvDir "Scripts\python.exe"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "      NVIDIA GPU detected — installing PyTorch with CUDA support..."
    uv pip install --python $PyExe torch --index-url https://download.pytorch.org/whl/cu121
}

$ReqFile = Join-Path $AppDir "OC\requirements.txt"
uv pip install --python $PyExe -r $ReqFile

# 4. Create .bat launchers
Write-Host "[4/4] Creating launchers in $BinDir..."
$HostBat = Join-Path $BinDir "orchest-host.bat"
@"
@echo off
cd /d "$AppDir\OC"
"$PyExe" apps\orchest.py %*
"@ | Out-File -Encoding ASCII $HostBat

$WorkerBat = Join-Path $BinDir "orchest-worker.bat"
@"
@echo off
cd /d "$AppDir\OC"
"$PyExe" apps\worker_node.py %*
"@ | Out-File -Encoding ASCII $WorkerBat

# 5. Create Desktop Shortcut (.lnk) with custom icon
Write-Host "[5/5] Creating Desktop shortcut..."
$IconPng = Join-Path $OrchestHome "orchest.png"
$IconIco = Join-Path $OrchestHome "orchest.ico"
& $PyExe (Join-Path $AppDir "OC\scripts\make_app_icon.py") --png $IconPng --ico $IconIco

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if (Test-Path $DesktopDir) {
    $ShortcutPath = Join-Path $DesktopDir "Orchest Computing.lnk"
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $HostBat
    $Shortcut.WorkingDirectory = Join-Path $AppDir "OC"
    $Shortcut.Description = "Orchest Computing — Distributed MLOps Platform"
    if (Test-Path $IconIco) { $Shortcut.IconLocation = $IconIco }
    $Shortcut.Save()
    Write-Host "      Desktop icon created at: $ShortcutPath"
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Installation Complete!" -ForegroundColor Green
Write-Host "  - Desktop Icon:    Orchest Computing (double-click to launch)"
Write-Host "  - Host Launcher:   $HostBat"
Write-Host "  - Worker Launcher: $WorkerBat"
Write-Host "========================================================================" -ForegroundColor Green

