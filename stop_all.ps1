# ==========================================================================
#  MPRSS - stop everything that start_all.ps1 started.
#  Run:   .\stop_all.bat
#  It does NOT touch the emulator or frida-server (leave them running).
# ==========================================================================
$ErrorActionPreference = 'Continue'
$Root    = $PSScriptRoot
$PidFile = Join-Path $Root '.mprss_pids.txt'
$Ports   = @(5000, 5001, 5002, 5003, 5004, 3000)

Write-Host ''
Write-Host '  MPRSS - stopping all modules' -ForegroundColor White

# 1) the windows we opened (taskkill /T also ends the Python / Node process inside each)
if (Test-Path $PidFile) {
    foreach ($line in (Get-Content $PidFile)) {
        $p = 0
        if ([int]::TryParse($line.Trim(), [ref]$p) -and $p -gt 0) {
            & taskkill.exe /PID $p /T /F 2>&1 | Out-Null
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host '  closed the service windows'
}

# 2) anything still listening on our ports (for example services you started by hand)
foreach ($port in $Ports) {
    $owners = @()
    try {
        $owners = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop | Select-Object -ExpandProperty OwningProcess -Unique
    } catch { $owners = @() }
    foreach ($o in $owners) {
        if ($o -gt 4) {
            & taskkill.exe /PID $o /T /F 2>&1 | Out-Null
            Write-Host ("  stopped the process using port " + $port)
        }
    }
}

Write-Host ''
Write-Host '  done.' -ForegroundColor Green
Write-Host ''
