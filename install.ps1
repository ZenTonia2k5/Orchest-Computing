# Smart Installer & Portable Launcher for Orchest Computing (Windows PowerShell)
$ErrorActionPreference = "Stop"

$PathConfigFile = Join-Path $env:USERPROFILE ".orchest_path"
$DefaultHome = if ($env:ORCHEST_HOME) {
    $env:ORCHEST_HOME
} elseif (Test-Path $PathConfigFile) {
    (Get-Content $PathConfigFile -Raw).Trim()
} else {
    Join-Path $env:USERPROFILE ".orchest"
}

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  Orchest Computing - Smart Installer (Windows)" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

$ExistingInstall = (Test-Path (Join-Path $DefaultHome "app\OC")) -or (Test-Path (Join-Path $DefaultHome ".install_complete"))
if (-not $env:ORCHEST_HOME -and -not $env:ORCHEST_NONINTERACTIVE -and -not $ExistingInstall) {
    $Picked = $null
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $Dialog = New-Object System.Windows.Forms.FolderBrowserDialog
        $Dialog.Description = "Select folder where Orchest Computing will be installed (or Cancel for default: $DefaultHome)"
        $Dialog.SelectedPath = if (Test-Path $DefaultHome) { $DefaultHome } else { $env:USERPROFILE }
        $Dialog.ShowNewFolderButton = $true
        Write-Host "Opening folder picker dialog..." -ForegroundColor Cyan
        if ($Dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK -and $Dialog.SelectedPath) {
            $Picked = $Dialog.SelectedPath.Trim()
        }
    } catch {
        $Picked = $null
    }
    if (-not $Picked) {
        $Chosen = Read-Host "Install directory [Press Enter for default: $DefaultHome]"
        $OrchestHome = if ($Chosen -and $Chosen.Trim()) { $Chosen.Trim().Trim('"') } else { $DefaultHome }
    } else {
        $OrchestHome = $Picked
    }
} else {
    $OrchestHome = $DefaultHome
}

# Persist chosen install directory so .exe launcher and uninstaller always find it
Set-Content -Path $PathConfigFile -Value $OrchestHome -Encoding ASCII -NoNewline

$AppDir = Join-Path $OrchestHome "app"
$VenvDir = Join-Path $OrchestHome "venv"
$BinDir = Join-Path $OrchestHome "bin"
$RepoUrl = if ($env:ORCHEST_REPO_URL) { $env:ORCHEST_REPO_URL } else { "https://github.com/ZenTonia2k5/Orchest-Computing.git" }

Write-Host "Installing into: $OrchestHome" -ForegroundColor Yellow

New-Item -ItemType Directory -Force -Path $OrchestHome, $BinDir | Out-Null
$MarkerFile = Join-Path $OrchestHome ".install_complete"
if (Test-Path $MarkerFile) { Remove-Item -Force $MarkerFile -ErrorAction SilentlyContinue }

# 1. Install uv if not present
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing uv..."
    powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
} else {
    Write-Host "[1/5] uv found."
}

# 2. Clone or download Orchest Computing (works even without git installed)
$HasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
if ($HasGit -and (Test-Path (Join-Path $AppDir ".git"))) {
    Write-Host "[2/5] Updating existing source in $AppDir..."
    git -C $AppDir pull --ff-only
} elseif ($HasGit) {
    Write-Host "[2/5] Cloning Orchest Computing into $AppDir..."
    if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
    git clone --depth 1 $RepoUrl $AppDir
} else {
    Write-Host "[2/5] Downloading Orchest Computing archive (git not found)..."
    $ZipUrl = "https://github.com/ZenTonia2k5/Orchest-Computing/archive/refs/heads/main.zip"
    $ZipFile = Join-Path $env:TEMP "orchest_main.zip"
    $ExtractTmp = Join-Path $env:TEMP "orchest_extract"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipFile -UseBasicParsing
    if (Test-Path $ExtractTmp) { Remove-Item -Recurse -Force $ExtractTmp }
    Expand-Archive -Path $ZipFile -DestinationPath $ExtractTmp -Force
    $ExtractedRoot = Get-ChildItem -Path $ExtractTmp -Directory | Select-Object -First 1
    if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
    Move-Item -Path $ExtractedRoot.FullName -Destination $AppDir
    Remove-Item -Force $ZipFile -ErrorAction SilentlyContinue
}

# 3. Create venv & install dependencies
Write-Host "[3/5] Setting up virtual environment at $VenvDir..."
if (-not (Test-Path $VenvDir)) {
    uv venv $VenvDir --python 3.12
}
$PyExe = Join-Path $VenvDir "Scripts\python.exe"
$env:UV_LINK_MODE = "copy"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "      NVIDIA GPU detected - installing PyTorch with CUDA support..."
    uv pip install --python $PyExe "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cu124
}

$ReqFile = Join-Path $AppDir "OC\requirements.txt"
uv pip install --python $PyExe -r $ReqFile

# 4. Create portable relative-path .bat launchers
Write-Host "[4/5] Creating portable launchers in $BinDir..."
$HostBat = Join-Path $BinDir "orchest-host.bat"
@"
@echo off
set "ORCHEST_HOME=%~dp0.."
for %%I in ("%ORCHEST_HOME%") do set "ORCHEST_HOME=%%~fI"
cd /d "%ORCHEST_HOME%\app\OC"
"%ORCHEST_HOME%\venv\Scripts\python.exe" apps\orchest.py %*
"@ | Out-File -Encoding ASCII $HostBat

$WorkerBat = Join-Path $BinDir "orchest-worker.bat"
@"
@echo off
set "ORCHEST_HOME=%~dp0.."
for %%I in ("%ORCHEST_HOME%") do set "ORCHEST_HOME=%%~fI"
cd /d "%ORCHEST_HOME%\app\OC"
"%ORCHEST_HOME%\venv\Scripts\python.exe" apps\worker_node.py %*
"@ | Out-File -Encoding ASCII $WorkerBat

# Copy uninstaller outside $OrchestHome to %TEMP% before running so Windows never locks the directory
$UninstallBat = Join-Path $BinDir "orchest-uninstall.bat"
@"
@echo off
set "ORCHEST_HOME=%~dp0.."
for %%I in ("%ORCHEST_HOME%") do set "ORCHEST_HOME=%%~fI"
copy /Y "%ORCHEST_HOME%\app\uninstall.ps1" "%TEMP%\orchest_uninstall.ps1" >nul
cd /d "%TEMP%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%TEMP%\orchest_uninstall.ps1"
pause
"@ | Out-File -Encoding ASCII $UninstallBat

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
    $Shortcut.Description = "Orchest Computing - Distributed MLOps Platform"
    if (Test-Path $IconIco) { $Shortcut.IconLocation = $IconIco }
    $Shortcut.Save()
    Write-Host "      Desktop icon created at: $ShortcutPath"
}

New-Item -ItemType File -Force -Path $MarkerFile | Out-Null

# Copy frozen launcher .exe into $OrchestHome if invoked from the .exe
$ExeCopy = Join-Path $OrchestHome "Orchest Computing.exe"
if ($env:ORCHEST_LAUNCHER_EXE -and (Test-Path $env:ORCHEST_LAUNCHER_EXE)) {
    try {
        if ((Resolve-Path $env:ORCHEST_LAUNCHER_EXE).Path -ne $ExeCopy) {
            Copy-Item -Path $env:ORCHEST_LAUNCHER_EXE -Destination $ExeCopy -Force
            Write-Host "      Launcher copied to: $ExeCopy"
        }
    } catch {}
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Installation Complete! (Location: $OrchestHome)" -ForegroundColor Green
Write-Host "  - Desktop Icon:    Orchest Computing (double-click to launch)"
Write-Host "  - Host Launcher:   $HostBat"
Write-Host "  - Worker Launcher: $WorkerBat"
Write-Host "  - Uninstaller:     $UninstallBat"
Write-Host "========================================================================" -ForegroundColor Green
