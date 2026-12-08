# ==========================================================================
#  MPRSS - start everything with ONE command
#
#  Put this file in the MPRSS root folder (the folder that contains the
#  MPRSS_Module... folders), then run:      .\start_all.bat
#
#  It does, in order:
#    1. prepares the emulator for Frida  (adb root, SELinux permissive, frida-server)
#    2. starts Module 2, 3, 1, 4 and the Orchestrator, each in its own window
#    3. starts the portal (npm start)
#    4. waits until every service answers and prints a status table
#
#  Options:   -DryRun       only print what would happen, start nothing
#             -NoEmulator   skip step 1 (emulator already prepared)
#             -NoPortal     skip step 3
# ==========================================================================
param(
    [switch]$DryRun,
    [switch]$NoEmulator,
    [switch]$NoPortal
)

# ---------------------------- SETTINGS (edit if needed) -------------------
# "python" works if Python is on PATH. If you use a virtual environment, put its
# full path here, e.g.  'C:\Users\numl-\...\venv\Scripts\python.exe'
$Python   = 'python'

$AdbPath  = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
$FridaServerOnDevice = '/data/local/tmp/frida-server'

# Optional: let the script start the emulator for you. Leave $AvdName empty if you
# always start the emulator yourself from Android Studio.  (Names: emulator -list-avds)
$AvdName     = ''
$EmulatorExe = Join-Path $env:LOCALAPPDATA 'Android\Sdk\emulator\emulator.exe'

$TsharkPath  = 'C:\Program Files\Wireshark\tshark.exe'

# Folder names are found by their start, so small renames do not break the script.
$Services = @(
    @{ Title='Module 2 - Static analysis';     Port=5000; Pattern='MPRSS_Module2*'; Sub='';              Run='api\app.py';               Health='/api/health' },
    @{ Title='Module 3 - Anomaly detection';   Port=5001; Pattern='MPRSS_Module3*'; Sub='';              Run='api\app.py';               Health='/api/health' },
    @{ Title='Module 1 - Behavioral analysis'; Port=5003; Pattern='MPRSS_Module1*'; Sub='';              Run='behavior_service.py';      Health='/api/health' },
    @{ Title='Module 4 - Explainable AI';      Port=5004; Pattern='MPRSS_Module4*'; Sub='';              Run='xai_service.py';           Health='/api/health' },
    @{ Title='Module 7 - Orchestrator';        Port=5002; Pattern='MPRSS_Module7*'; Sub='';              Run='module7_orchestrator.py';  Health='/api/health' }
)
$Portal = @{ Title='Portal (website)'; Port=3000; Pattern='MPRSS_Module6*'; Sub='mprss_portal' }

$WaitSeconds       = 90     # how long to wait for each Python service
$PortalWaitSeconds = 180    # the website needs longer to compile the first time
# --------------------------------------------------------------------------

$ErrorActionPreference = 'Continue'
$Root    = $PSScriptRoot
$PidFile = Join-Path $Root '.mprss_pids.txt'

function Say($msg, $color = 'Gray') { Write-Host $msg -ForegroundColor $color }
function Step($msg) { Write-Host ''; Write-Host $msg -ForegroundColor Cyan }

function Test-Port([int]$port) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $iar = $c.BeginConnect('localhost', $port, $null, $null)
        $ok = $iar.AsyncWaitHandle.WaitOne(700)
        $up = ($ok -and $c.Connected)
        $c.Close()
        return $up
    } catch { return $false }
}

function Test-Http([string]$url) {
    try {
        $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500)
    } catch { return $false }
}

function Find-Folder([string]$pattern, [string]$sub) {
    $d = Get-ChildItem -LiteralPath $Root -Directory -Filter $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $d) { return $null }
    if ($sub) { return (Join-Path $d.FullName $sub) }
    return $d.FullName
}

function Adb-Text {
    # run adb, return its output (stdout + stderr) as one trimmed string
    $out = & $AdbPath @args 2>&1 | Out-String
    return $out.Trim()
}

function Wait-Device([int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        if ((Adb-Text get-state) -eq 'device') { return $true }
        Start-Sleep -Seconds 2
    }
    return $false
}

# ---------------------------------------------------------------------------
Write-Host ''
Write-Host '  MPRSS - starting all modules' -ForegroundColor White
Say  ("  root folder: " + $Root)
if ($DryRun) { Say '  DRY RUN: nothing will be started.' 'Yellow' }

# ---------------- 0. basic checks ----------------
Step '0. Checking tools'
if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    Say ("  [X] Python not found ('" + $Python + "'). Install Python or set `$Python at the top of this file.") 'Red'
    exit 1
}
Say ("  [ok] Python: " + (& $Python --version 2>&1 | Out-String).Trim())
if (-not $NoPortal) {
    if (Get-Command npm -ErrorAction SilentlyContinue) { Say '  [ok] npm found' }
    else { Say '  [!] npm not found - the website will not start (install Node.js, or use -NoPortal).' 'Yellow' }
}
if (Test-Path $TsharkPath) { Say '  [ok] Wireshark/tshark found' }
else { Say ("  [!] tshark not found at " + $TsharkPath + " - network capture will fail.") 'Yellow' }

# ---------------- 1. emulator ----------------
if ($NoEmulator) {
    Step '1. Emulator preparation skipped (-NoEmulator)'
}
else {
    Step '1. Preparing the emulator for Frida'
    if (-not (Test-Path $AdbPath)) {
        Say ("  [!] adb not found at " + $AdbPath + " - skipping emulator preparation.") 'Yellow'
    }
    elseif ($DryRun) {
        Say '  would run: adb root; adb shell setenforce 0; start frida-server if it is not running'
    }
    else {
        [void](Adb-Text start-server)
        if ((Adb-Text get-state) -ne 'device') {
            if ($AvdName -and (Test-Path $EmulatorExe)) {
                Say ("  starting emulator '" + $AvdName + "' ...")
                Start-Process -FilePath $EmulatorExe -ArgumentList @('-avd', $AvdName) | Out-Null
            }
            else {
                Say '  No emulator is connected. Waiting up to 2 minutes - start it from Android Studio now...' 'Yellow'
            }
            if (-not (Wait-Device 180)) {
                Say '  [!] No emulator found. Services will still start, but analysis will fail until it is running.' 'Yellow'
            }
        }
        if ((Adb-Text get-state) -eq 'device') {
            # wait until Android has finished booting
            $end = (Get-Date).AddSeconds(120)
            while ((Get-Date) -lt $end -and (Adb-Text shell getprop sys.boot_completed) -ne '1') { Start-Sleep -Seconds 2 }

            [void](Adb-Text root)
            Start-Sleep -Seconds 3
            [void](Wait-Device 30)
            [void](Adb-Text shell setenforce 0)
            $enf = Adb-Text shell getenforce
            if ($enf -match 'Permissive') { Say '  [ok] adb is root, SELinux is Permissive' }
            else { Say ("  [!] SELinux says '" + $enf + "' - Frida will time out. Is this an emulator image that allows 'adb root'?") 'Yellow' }

            $pid1 = Adb-Text shell pidof frida-server
            if (-not ($pid1 -match '^\d+')) {
                Say '  frida-server is not running - starting it ...'
                [void](Adb-Text shell ("nohup " + $FridaServerOnDevice + " >/dev/null 2>&1 &"))
                Start-Sleep -Seconds 3
                $pid1 = Adb-Text shell pidof frida-server
            }
            if ($pid1 -match '^\d+') { Say ("  [ok] frida-server running (pid " + ($pid1 -split '\s+')[0] + ")") }
            else { Say ("  [!] frida-server did not start. Check that " + $FridaServerOnDevice + " exists on the emulator.") 'Yellow' }
        }
    }
}

# ---------------- 2. python services ----------------
Step '2. Starting the Python services'
$started = @()      # services we launched this time (we wait for these)
$pids    = @()

foreach ($s in $Services) {
    $dir = Find-Folder $s.Pattern $s.Sub
    if (-not $dir) {
        Say ("  [X] " + $s.Title + ": no folder named '" + $s.Pattern + "' inside " + $Root) 'Red'
        $s.State = 'folder missing'
        continue
    }
    if (-not (Test-Path (Join-Path $dir $s.Run))) {
        Say ("  [X] " + $s.Title + ": file not found: " + (Join-Path $dir $s.Run)) 'Red'
        $s.State = 'file missing'
        continue
    }
    if (Test-Port $s.Port) {
        Say ("  [ok] " + $s.Title + " already running on port " + $s.Port + " - left alone")
        $s.State = 'already running'
        $s.Skip = $true
        continue
    }
    $cmd = "`$Host.UI.RawUI.WindowTitle = '" + $s.Title + " (port " + $s.Port + ")'; Set-Location -LiteralPath '" + $dir + "'; & '" + $Python + "' " + $s.Run
    if ($DryRun) {
        Say ("  would start: " + $s.Title + "  (port " + $s.Port + ")  in  " + $dir)
        $s.State = 'dry run'
        continue
    }
    $proc = Start-Process -FilePath 'powershell.exe' -PassThru -ArgumentList @('-NoLogo', '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', ('"' + $cmd + '"'))
    $pids += $proc.Id
    $started += $s
    Say ("  started " + $s.Title + "  (port " + $s.Port + ")")
    Start-Sleep -Milliseconds 700
}

# ---------------- 3. portal ----------------
Step '3. Starting the website (portal)'
$portalDir = $null
if ($NoPortal) {
    Say '  skipped (-NoPortal)'
    $Portal.State = 'skipped'
}
else {
    $portalDir = Find-Folder $Portal.Pattern $Portal.Sub
    if (-not $portalDir -or -not (Test-Path (Join-Path $portalDir 'package.json'))) {
        Say ("  [X] portal folder with package.json not found under " + $Root) 'Red'
        $Portal.State = 'folder missing'
    }
    elseif (Test-Port $Portal.Port) {
        Say ("  [ok] website already running on port " + $Portal.Port + " - left alone")
        $Portal.State = 'already running'
    }
    elseif ($DryRun) {
        Say ("  would run 'npm start' in " + $portalDir)
        $Portal.State = 'dry run'
    }
    else {
        $cmd = "`$Host.UI.RawUI.WindowTitle = 'Portal (port 3000)'; Set-Location -LiteralPath '" + $portalDir + "'; if (-not (Test-Path node_modules)) { Write-Host 'First run: installing packages (a few minutes)...'; npm install }; npm start"
        $proc = Start-Process -FilePath 'powershell.exe' -PassThru -ArgumentList @('-NoLogo', '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', ('"' + $cmd + '"'))
        $pids += $proc.Id
        $Portal.Started = $true
        Say '  started the website (it opens in your browser when ready)'
    }
}

if ($pids.Count -gt 0) { $pids | Set-Content -Path $PidFile }

# ---------------- 4. wait + status ----------------
if (-not $DryRun) {
    Step '4. Waiting for the services to answer'
    foreach ($s in $started) {
        $end = (Get-Date).AddSeconds($WaitSeconds)
        $ok = $false
        while ((Get-Date) -lt $end) {
            if (Test-Http ("http://localhost:" + $s.Port + $s.Health)) { $ok = $true; break }
            Start-Sleep -Seconds 2
        }
        if ($ok) { $s.State = 'READY' } else { $s.State = 'NOT RESPONDING' }
        $col = 'Green'; if (-not $ok) { $col = 'Red' }
        Say ("  " + $s.Title.PadRight(34) + " " + $s.State) $col
    }
    if ($Portal.Started) {
        $end = (Get-Date).AddSeconds($PortalWaitSeconds)
        $ok = $false
        while ((Get-Date) -lt $end) {
            if (Test-Http 'http://localhost:3000') { $ok = $true; break }
            Start-Sleep -Seconds 3
        }
        if ($ok) { $Portal.State = 'READY' } else { $Portal.State = 'NOT RESPONDING' }
        $col = 'Green'; if (-not $ok) { $col = 'Red' }
        Say ("  " + $Portal.Title.PadRight(34) + " " + $Portal.State) $col
    }
}

# ---------------- summary ----------------
Step 'Summary'
foreach ($s in $Services) {
    $state = $s.State; if (-not $state) { $state = '-' }
    Say ("  " + $s.Title.PadRight(34) + " port " + $s.Port + "   " + $state)
}
$pstate = $Portal.State; if (-not $pstate) { $pstate = '-' }
Say ("  " + $Portal.Title.PadRight(34) + " port " + $Portal.Port + "   " + $pstate)
Write-Host ''
Say '  Open:  http://localhost:3000' 'White'
Say '  Stop everything later with:  .\stop_all.bat' 'Gray'
Say '  If a service says NOT RESPONDING, look at its own window - the error is printed there.' 'Gray'
Write-Host ''
