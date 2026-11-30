# Uninstaller for Orchest Computing (Windows PowerShell)
$ErrorActionPreference = "SilentlyContinue"

$OrchestHome = if ($env:ORCHEST_HOME) { $env:ORCHEST_HOME } else { Join-Path $env:USERPROFILE ".orchest" }

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  Orchest Computing - Uninstaller (Windows)" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

Write-Host "[1/4] Stopping running Orchest processes..."
Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and (
        $_.CommandLine -like "*apps\orchest.py*" -or
        $_.CommandLine -like "*apps\worker_node.py*" -or
        $_.ExecutablePath -like "$OrchestHome*"
    )
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

Write-Host "[2/4] Removing Desktop shortcut..."
$DesktopDir = [Environment]::GetFolderPath("Desktop")
if (Test-Path $DesktopDir) {
    $ShortcutPath = Join-Path $DesktopDir "Orchest Computing.lnk"
    if (Test-Path $ShortcutPath) { Remove-Item -Force $ShortcutPath }
}

Write-Host "[3/4] Cleaning temporary installer files..."
Remove-Item -Force (Join-Path $env:TEMP "orchest_install.ps1")
Remove-Item -Force (Join-Path $env:TEMP "orchest_main.zip")
Remove-Item -Recurse -Force (Join-Path $env:TEMP "orchest_extract")

Write-Host "[4/4] Removing Orchest directory ($OrchestHome)..."
if (Test-Path $OrchestHome) {
    Start-Sleep -Milliseconds 500
    Remove-Item -Recurse -Force $OrchestHome
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Orchest Computing has been completely uninstalled." -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
