# VoiceAI Live: start the voice demo in the background (no window) and, with -Open, open it in an Edge app window.
#
#   powershell -ExecutionPolicy Bypass -File live\start_live.ps1 -Open
#   powershell -ExecutionPolicy Bypass -File live\start_live.ps1 -Open -Today 2026-11-09   # rehearse another day
#   powershell -ExecutionPolicy Bypass -File live\start_live.ps1 -Open -KeepAudio          # fixing hearing problems:
#       each sentence heard is saved as a WAV in Local\VoiceAI_TTS\logs\heard (off by default: no audio is kept)
#
# The server listens on this laptop only (127.0.0.1). Stop it with live\stop_live.ps1.
param([int]$Port = 8765, [switch]$Open, [string]$Today = "", [string]$Persona = "", [switch]$KeepAudio)

$here = $PSScriptRoot
$project = Split-Path $here
$tts = "C:\Users\you\Local\VoiceAI_TTS"
$python = "$tts\.venv\Scripts\python.exe"
$logs = "$tts\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Test-Live {
    try { return (Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/api/health" -TimeoutSec 2).StatusCode -eq 200 }
    catch { return $false }
}

if (Test-Live) {
    "VoiceAI Live is already running."
} else {
    $env:PYTHONIOENCODING = "utf-8"
    $serverArgs = @("`"$here\server.py`"", "--port", $Port, "--log-dir", "`"$logs`"")
    if ($KeepAudio) { $serverArgs += @("--keep-audio", "`"$logs\heard`"") }
    # No output redirection: Start-Process then launches the server on its own, not tied to this window or shell.
    # The server writes its own logs (--log-dir).
    Start-Process -FilePath $python -ArgumentList $serverArgs -WorkingDirectory $project -WindowStyle Hidden
    "Starting VoiceAI Live (about 20 seconds)..."
    for ($i = 0; $i -lt 90 -and -not (Test-Live); $i++) { Start-Sleep -Seconds 1 }
    if (-not (Test-Live)) { "VoiceAI Live didn't start: see $logs\live_server_errors.log"; exit 1 }
    "VoiceAI Live started."
}

$query = @()
if ($Today) { $query += "today=$Today" }
if ($Persona) { $query += "persona=$([uri]::EscapeDataString($Persona))" }
$url = "http://localhost:$Port/" + $(if ($query) { "?" + ($query -join "&") } else { "" })
"Open $url"
if ($Open) {
    $edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
    if (-not (Test-Path $edge)) { $edge = "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe" }
    Start-Process -FilePath $edge -ArgumentList @("--app=$url", "--window-size=1600,900")
}
