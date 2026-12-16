<#
SUPRA - keep the Android phone's USB tunnels alive during a demo.

Checks every few seconds that the phone is attached and that these tunnels
exist, and recreates any that are missing (they are lost on every USB drop):
    adb reverse tcp:8000   phone -> backend API
    adb reverse tcp:8766   phone -> GPS receiver
    adb forward tcp:8080   laptop -> IP Webcam (http://127.0.0.1:8080/video)

It only touches these tunnels. It does not start or stop the backend, the
dashboard, a pipeline session or any phone app. Stop it with Ctrl+C; the
tunnels stay in place.

Usage (from C:\Users\HP-VICTUS\Desktop\SUPRA):
  powershell -ExecutionPolicy Bypass -File .\tools\keep_phone_connected.ps1
  ... -IntervalSeconds 5
  ... -Once              check and repair once; exit code 0 = all tunnels ready
#>
param(
    [ValidateRange(1, 60)][int]$IntervalSeconds = 2,
    [string]$Serial = "RZCX40Y7RHN",
    [string]$Adb = (Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"),
    [switch]$Once
)
$ErrorActionPreference = "Continue"   # adb writes to stderr; exit codes are checked explicitly

$Tunnels = @(
    @{ Kind = "reverse"; Port = "tcp:8000"; Name = "backend API" },
    @{ Kind = "reverse"; Port = "tcp:8766"; Name = "GPS" },
    @{ Kind = "forward"; Port = "tcp:8080"; Name = "camera" }
)

function Say([string]$Message, [string]$Color = "Gray") {
    Write-Host ("{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $Message) -ForegroundColor $Color
}

# "device", "unauthorized", "offline", or "missing"
function Get-PhoneState {
    foreach ($line in @(& $Adb devices 2>$null)) {
        if ($line -match ("^" + [regex]::Escape($Serial) + "\s+(\S+)")) { return $Matches[1] }
    }
    return "missing"
}

function Test-Tunnel($Tunnel) {
    $port = [regex]::Escape($Tunnel.Port)
    # forward --list covers every device, so its first column must be our serial
    $owner = if ($Tunnel.Kind -eq "forward") { [regex]::Escape($Serial) } else { "\S+" }
    $lines = @(& $Adb -s $Serial $Tunnel.Kind --list 2>$null)
    return [bool]($lines -match "^$owner\s+$port\s+$port\s*$")
}

# Returns a status text; "ready" means every tunnel exists.
function Repair-Tunnels {
    $state = Get-PhoneState
    if ($state -ne "device") { return $state }
    $failed = @()
    foreach ($t in $Tunnels) {
        if (Test-Tunnel $t) { continue }
        & $Adb -s $Serial $t.Kind $t.Port $t.Port 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0 -and (Test-Tunnel $t)) {
            Say "Restored $($t.Name) ($($t.Kind) $($t.Port))" "Green"
        } else {
            $failed += "$($t.Name) ($($t.Port))"
        }
    }
    if ($failed) { return "failed: " + ($failed -join ", ") }
    return "ready"
}

if (-not (Test-Path $Adb)) { Say "ERROR: adb not found at $Adb" "Red"; exit 2 }

if (-not $Once) { Say "Watching phone $Serial every $IntervalSeconds s. Press Ctrl+C to stop." }
$last = ""
while ($true) {
    $status = Repair-Tunnels
    if ($status -ne $last) {       # report changes only
        switch -Wildcard ($status) {
            "ready"        { Say "Phone connected, all tunnels ready. Keep the SUPRA IMU app in front." "Green" }
            "missing"      { Say "Phone not found. Check the USB cable and that USB debugging is on." "Yellow" }
            "unauthorized" { Say "Phone needs approval: unlock it and accept the USB debugging prompt." "Yellow" }
            "failed*"      { Say "Could not create a tunnel - $status. Retrying." "Red" }
            default        { Say "Phone state is '$status'. Waiting for it to come back." "Yellow" }
        }
        $last = $status
    }
    if ($Once) { if ($status -eq "ready") { exit 0 } else { exit 1 } }
    Start-Sleep -Seconds $IntervalSeconds
}
