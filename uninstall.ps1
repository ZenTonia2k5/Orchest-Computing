# Uninstaller for Orchest Computing (Windows PowerShell)
$ErrorActionPreference = "Continue"

$PathConfigFile = Join-Path $env:USERPROFILE ".orchest_path"
$OrchestHome = if ($env:ORCHEST_HOME) {
    $env:ORCHEST_HOME
} elseif (Test-Path $PathConfigFile) {
    (Get-Content $PathConfigFile -Raw).Trim()
} else {
    Join-Path $env:USERPROFILE ".orchest"
}

# Move CWD out of $OrchestHome so Windows does not lock the folder
Set-Location $env:TEMP

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  Orchest Computing - Uninstaller (Windows)" -ForegroundColor Cyan
Write-Host "  Target directory: $OrchestHome" -ForegroundColor Yellow
Write-Host "========================================================================" -ForegroundColor Cyan

Write-Host "[1/4] Stopping running Orchest processes..."
Get-CimInstance Win32_Process | Where-Object {
    ($_.CommandLine -and (
        $_.CommandLine -like "*apps\orchest.py*" -or
        $_.CommandLine -like "*apps\worker_node.py*" -or
        $_.CommandLine -like "*$OrchestHome*"
    )) -or ($_.ExecutablePath -and $_.ExecutablePath -like "$OrchestHome*")
} | ForEach-Object {
    try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
}

# Also kill any process listening on ports 8000 / 5555 if started by Orchest
foreach ($p in @(8000, 5555)) {
    try {
        Get-NetTCPConnection -LocalPort $p -ErrorAction SilentlyContinue | ForEach-Object {
            if ($_.OwningProcess -gt 0) {
                Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {}
}

Start-Sleep -Milliseconds 800

Write-Host "[2/4] Removing Desktop shortcut..."
$DesktopDir = [Environment]::GetFolderPath("Desktop")
if (Test-Path $DesktopDir) {
    $ShortcutPath = Join-Path $DesktopDir "Orchest Computing.lnk"
    if (Test-Path $ShortcutPath) {
        Remove-Item -Force $ShortcutPath
        Write-Host "      Removed: $ShortcutPath"
    }
}

Write-Host "[3/4] Cleaning temporary installer files..."
Remove-Item -Force (Join-Path $env:TEMP "orchest_install.ps1") -ErrorAction SilentlyContinue
Remove-Item -Force (Join-Path $env:TEMP "orchest_main.zip") -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force (Join-Path $env:TEMP "orchest_extract") -ErrorAction SilentlyContinue

Write-Host "[4/4] Removing Orchest directory ($OrchestHome)..."
if (Test-Path $OrchestHome) {
    cmd /c "rmdir /s /q `"$OrchestHome`""
    if (Test-Path $OrchestHome) {
        Remove-Item -Recurse -Force $OrchestHome -ErrorAction SilentlyContinue
    }
}
if (Test-Path $PathConfigFile) {
    Remove-Item -Force $PathConfigFile -ErrorAction SilentlyContinue
}

Write-Host ""
if (Test-Path $OrchestHome) {
    Write-Host "Warning: Some files in $OrchestHome could not be removed (possibly open in another window)." -ForegroundColor Yellow
} else {
    Write-Host "========================================================================" -ForegroundColor Green
    Write-Host "  Orchest Computing has been completely uninstalled." -ForegroundColor Green
    Write-Host "========================================================================" -ForegroundColor Green
}
