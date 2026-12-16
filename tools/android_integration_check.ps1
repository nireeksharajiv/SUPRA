<#
SUPRA - real Android phone -> FastAPI backend integration check (Windows, USB).

What it does, in order (nothing is deleted; no Git commands):
  1. Uses the project venv ml\.venv (Python 3.13). Installs httpx==0.29.0 into
     that venv ONLY if missing (pinned in requirements-dev.txt; needed by
     FastAPI's TestClient). Never touches global Python.
  2. Unless -SkipTests: runs the backend/telemetry tests, then the full suite.
  3. Refuses to start if anything already listens on 8000, 8765 or 8766.
  4. Starts  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
     and checks that ONE process owns 8000 and 8766, and nothing owns 8765.
  5. adb reverse tcp:8000 and tcp:8766, restarts com.supra.imu.test.
  6. Polls the four IMU/GPS API endpoints every 5 s for -Seconds seconds.
  7. Saves logcat (tag SUPRA_IMU), backend log, API snapshots and port owners.
Results: logs\integration\<timestamp>\  (logs\ is ignored by Git).
The backend is LEFT RUNNING for the dashboard unless -StopBackend is given.

Usage (from C:\Users\HP-VICTUS\Desktop\SUPRA):
  powershell -ExecutionPolicy Bypass -File .\tools\android_integration_check.ps1
  ... -SkipTests -Seconds 120
#>
param(
    [int]$Seconds = 90,
    [switch]$SkipTests,
    [switch]$StopBackend,
    [string]$Serial = "RZCX40Y7RHN",
    [string]$Package = "com.supra.imu.test"
)
$ErrorActionPreference = "Continue"   # native tools (pip, pytest, adb) write to stderr; each step is checked explicitly
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root "ml\.venv\Scripts\python.exe"
$Adb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Out = Join-Path $Root "logs\integration\$Stamp"
New-Item -ItemType Directory -Force $Out | Out-Null
$Summary = Join-Path $Out "summary.txt"
function Say([string]$m) { Write-Host $m; Add-Content -Path $Summary -Value $m -Encoding UTF8 }
function PortOwners {
    $rows = @()
    foreach ($p in 8000, 8765, 8766) {
        $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
        foreach ($x in $c) {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($x.OwningProcess)"
            $rows += [pscustomobject]@{ Port = $p; Address = $x.LocalAddress; PID = $x.OwningProcess; CommandLine = $proc.CommandLine }
        }
    }
    return $rows
}
function GetJson([string]$path) {
    try { return Invoke-RestMethod -Uri "http://127.0.0.1:8000$path" -TimeoutSec 5 }
    catch { return [pscustomobject]@{ request_error = $_.Exception.Message } }
}

Say "SUPRA Android integration check $Stamp"
Say "Output folder: $Out"

# 1. Environment --------------------------------------------------------------
if (-not (Test-Path $Py)) { Say "ERROR: $Py not found"; exit 2 }
Say ("venv python: " + (& $Py --version 2>&1))
$free = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
Say "C: free space: $free GB"
& $Py -c "import importlib.util as u; [print(n, 'OK' if u.find_spec(n) else 'MISSING') for n in ('fastapi','uvicorn','websockets','httpx','pytest','anyio','pydantic','cv2','numpy')]" 2>&1 | Tee-Object -FilePath (Join-Path $Out "env_imports.txt")
& $Py -m pip list --format=freeze 2>$null | Out-File (Join-Path $Out "pip_freeze.txt") -Encoding utf8
$hasHttpx = (& $Py -c "import importlib.util as u; print(bool(u.find_spec('httpx')))").Trim()
if ($hasHttpx -ne "True") {
    if ($free -lt 1) { Say "ERROR: httpx missing and C: has < 1 GB free; not installing"; exit 2 }
    Say "Installing httpx==0.29.0 into ml\.venv (pinned in requirements-dev.txt)"
    & $Py -m pip install "httpx==0.29.0" 2>&1 | Out-File (Join-Path $Out "pip_install_httpx.txt") -Encoding utf8
    Say ("httpx now: " + (& $Py -c "import httpx; print(httpx.__version__)" 2>&1))
}

# 2. Tests ---------------------------------------------------------------------
if (-not $SkipTests) {
    $focused = @("tests/test_backend_gps.py","tests/test_backend_imu.py","tests/test_backend_health.py",
                 "tests/test_imu_receiver.py","tests/test_imu_telemetry.py","tests/test_telemetry_service.py",
                 "tests/test_telemetry_state.py","tests/test_nmea_gps.py","tests/test_integration_runtime.py",
                 "tests/test_stream_config_bom.py")
    Say "Running focused backend/telemetry/runtime tests..."
    & $Py -m pytest @focused -q -rfE 2>&1 | Out-File (Join-Path $Out "tests_focused.txt") -Encoding utf8
    Say ("  " + (Get-Content (Join-Path $Out "tests_focused.txt") -Tail 1))
    Say "Running full test suite..."
    & $Py -m pytest tests -q -rfE 2>&1 | Out-File (Join-Path $Out "tests_full.txt") -Encoding utf8
    Say ("  " + (Get-Content (Join-Path $Out "tests_full.txt") -Tail 1))
}

# 3. Ports must be free --------------------------------------------------------
$before = PortOwners
$before | Format-Table -AutoSize | Out-String -Width 400 | Out-File (Join-Path $Out "ports_before.txt") -Encoding utf8
if ($before) { Say "ERROR: ports already in use (see ports_before.txt). Stop those programs first:"; $before | ForEach-Object { Say ("  {0} PID {1} {2}" -f $_.Port, $_.PID, $_.CommandLine) }; exit 3 }

# 4. Start backend -------------------------------------------------------------
$backendOut = Join-Path $Out "backend_stdout.log"; $backendErr = Join-Path $Out "backend_stderr.log"
$proc = Start-Process -FilePath $Py -ArgumentList "-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000" `
        -WorkingDirectory $Root -RedirectStandardOutput $backendOut -RedirectStandardError $backendErr -PassThru -WindowStyle Minimized
Say "Backend started, PID $($proc.Id)"
$deadline = (Get-Date).AddSeconds(40)
do { Start-Sleep -Milliseconds 500; $owners = PortOwners } until (((@($owners | Where-Object Port -eq 8000).Count -gt 0) -and (@($owners | Where-Object Port -eq 8766).Count -gt 0)) -or (Get-Date) -gt $deadline -or $proc.HasExited)
$owners | Format-Table -AutoSize | Out-String -Width 400 | Out-File (Join-Path $Out "ports_after.txt") -Encoding utf8
$owners | ForEach-Object { Say ("  port {0} {1} PID {2}" -f $_.Port, $_.Address, $_.PID) }
if ($proc.HasExited) { Say "ERROR: backend exited (code $($proc.ExitCode)); see backend_stderr.log"; exit 4 }
$pids = @($owners | Where-Object { $_.Port -in 8000, 8766 } | Select-Object -ExpandProperty PID -Unique)
$p8765 = @($owners | Where-Object Port -eq 8765)
# A venv's Scripts\python.exe on Windows is a launcher that starts the real
# interpreter as a CHILD process; the server PID is that child, not $proc.Id.
$ServerPid = $null
if ($pids.Count -eq 1) {
    $srv = Get-CimInstance Win32_Process -Filter "ProcessId=$($pids[0])"
    if ($pids[0] -eq $proc.Id -or $srv.ParentProcessId -eq $proc.Id) { $ServerPid = [int]$pids[0] }
    Say ("Server PID $($pids[0]) (parent $($srv.ParentProcessId)); launcher PID $($proc.Id)")
}
Say ("Port check: 8000+8766 owned by one process started by this script = " + ($ServerPid -ne $null) + "; 8765 listeners = " + $p8765.Count)
Say ("Health: " + ((GetJson "/api/health") | ConvertTo-Json -Compress -Depth 4))

# 5. Phone ---------------------------------------------------------------------
if (-not (Test-Path $Adb)) { Say "ERROR: adb not found at $Adb"; exit 5 }
& $Adb devices -l 2>&1 | Out-File (Join-Path $Out "adb_devices.txt") -Encoding utf8
& $Adb -s $Serial reverse tcp:8000 tcp:8000 | Out-Null
& $Adb -s $Serial reverse tcp:8766 tcp:8766 | Out-Null
$rev = & $Adb -s $Serial reverse --list
Say ("adb reverse: " + ($rev -join " | "))
& $Adb -s $Serial shell dumpsys package $Package 2>&1 | Select-String "versionName|lastUpdateTime|firstInstallTime|codePath" | Out-File (Join-Path $Out "app_package.txt") -Encoding utf8
& $Adb -s $Serial logcat -c
& $Adb -s $Serial shell am force-stop $Package
& $Adb -s $Serial shell monkey -p $Package -c android.intent.category.LAUNCHER 1 2>&1 | Out-Null
Say "App $Package restarted at $(Get-Date -Format o); collecting for $Seconds s (keep the phone unlocked, app on screen)"

# 6. Poll APIs -----------------------------------------------------------------
$snapFile = Join-Path $Out "api_snapshots.jsonl"
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    $snap = [ordered]@{ t = (Get-Date -Format o)
        imu_status = GetJson "/api/imu/status"; imu_latest = GetJson "/api/imu/latest"
        gps_status = GetJson "/api/gps/status"; gps_latest = GetJson "/api/gps/latest" }
    ($snap | ConvertTo-Json -Compress -Depth 8) | Add-Content -Path $snapFile -Encoding UTF8
    Start-Sleep -Seconds 5
}

# 7. Evidence ------------------------------------------------------------------
& $Adb -s $Serial logcat -d -v threadtime -s SUPRA_IMU 2>&1 | Out-File (Join-Path $Out "logcat_supra_imu.txt") -Encoding utf8
$owners2 = PortOwners
$owners2 | Format-Table -AutoSize | Out-String -Width 400 | Out-File (Join-Path $Out "ports_end.txt") -Encoding utf8
$is = GetJson "/api/imu/status"; $gs = GetJson "/api/gps/status"
Say ("IMU: connected=$($is.connected) accepted=$($is.packets_accepted) invalid=$($is.packets_invalid) missing=$($is.packets_missing) last_seq=$($is.last_sequence) last_packet=$($is.last_packet_at_utc)")
$g = $gs.latest
if ($g -and $g.latitude -ne $null) {
    Say ("GPS: status=$($gs.status) provider=$($g.provider) accuracy_m=$($g.accuracy_m) seq=$($g.sequence_number) age_s=$($gs.data_age_seconds) lat~" + [math]::Round($g.latitude, 2) + " lon~" + [math]::Round($g.longitude, 2) + " (rounded here; full values in api_snapshots.jsonl)")
} else { Say ("GPS: status=$($gs.status) connection=$($gs.connection_status) error=$($gs.error) (no valid fix stored)") }

$stopIds = @($ServerPid, $proc.Id) | Where-Object { $_ } | Select-Object -Unique
if ($StopBackend) { Stop-Process -Id $stopIds -ErrorAction SilentlyContinue; Say "Backend stopped." }
else { Say ("Backend LEFT RUNNING (server PID $ServerPid, launcher PID $($proc.Id)). Stop it with:  Stop-Process -Id " + ($stopIds -join ",")) }
Say "Done. Evidence in $Out"
