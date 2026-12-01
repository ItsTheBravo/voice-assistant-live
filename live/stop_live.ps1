# VoiceAI Live: stop the voice demo's server (the process that wrote Local\VoiceAI_TTS\logs\live_server.pid).
$pidFile = "C:\Users\you\Local\VoiceAI_TTS\logs\live_server.pid"
if (-not (Test-Path $pidFile)) { "VoiceAI Live isn't running (no $pidFile)."; exit 0 }
$serverPid = [int](Get-Content $pidFile -Raw).Trim()
$process = Get-Process -Id $serverPid -ErrorAction SilentlyContinue
if ($process) {
    Stop-Process -Id $serverPid -Force
    "VoiceAI Live stopped (process $serverPid)."
} else {
    "VoiceAI Live wasn't running."
}
Remove-Item $pidFile -ErrorAction SilentlyContinue
