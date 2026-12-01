# Rebuild the VoiceAI_TTS environment from scratch, in this folder only. Safe to re-run.
# No admin, no installers, no PATH or registry changes: the uv settings below
# last for this PowerShell process only.
#
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# Needs: the Python launcher `py` (any Python 3) and internet access to PyPI and
# GitHub (python-build-standalone, kokoro-onnx release files).

$root = $PSScriptRoot
$env:UV_CACHE_DIR = "$root\.uv\cache"            # wheel cache inside this folder
$env:UV_PYTHON_INSTALL_DIR = "$root\.uv\python"  # standalone CPython inside this folder
$env:UV_LINK_MODE = "copy"
$env:UV_SYSTEM_CERTS = "1"                       # use the Windows certificate store (uv's bundled roots were rejected on 8 Nov 2026)
$env:UV_HTTP_RETRIES = "12"                      # github.com release links returned 504s

function Step([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $($argv -join ' ')" }
}

$python = "$root\.venv\Scripts\python.exe"
Step "py" @("-m", "pip", "install", "--user", "--quiet", "uv")
Step "py" @("-m", "uv", "python", "install", "3.12", "--no-bin", "--no-registry")
if (-not (Test-Path $python)) { Step "py" @("-m", "uv", "venv", "--python", "3.12", "$root\.venv") }
# --no-deps: misaki is used only for its British lexicon and espeak fallback, not its spaCy/PyTorch stack
Step "py" @("-m", "uv", "pip", "install", "--python", $python, "--no-deps", "-r", "$root\requirements.txt")
Step $python @("$root\download_models.py")
Step "py" @("-m", "uv", "cache", "clean")
Step $python @("$root\tts.py", "--voice", "bf_emma", "--text", "Bannerc Naas. Setup check.", "--out", "$root\logs\setup_check.mp3")
