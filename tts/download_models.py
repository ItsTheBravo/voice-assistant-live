"""Download the Kokoro v1.0 ONNX model files into .\\models, resumable and checksum-verified.

On 8 Nov 2026 the github.com/.../releases/download/... links returned 504
Gateway Time-out from this laptop almost every time, while the GitHub API asset
endpoint (api.github.com/.../releases/assets/<id>) worked at once. So files are
fetched through the API endpoint first and the plain release link second, with
retries and HTTP Range resume, then checked against the SHA-256 that GitHub
publishes for each release asset.

    .venv\\Scripts\\python.exe download_models.py            # fp32 + int8 + voices
    .venv\\Scripts\\python.exe download_models.py --only voices-v1.0.bin
"""

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
API_ASSET = "https://api.github.com/repos/thewh1teagle/kokoro-onnx/releases/assets/{}"
# name: (GitHub asset id, SHA-256) from release model-files-v1.1
FILES = {
    "kokoro-v1.0.onnx": (520133700, "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a"),
    "kokoro-v1.0.int8.onnx": (520133701, "ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c"),
    "voices-v1.0.bin": (520134664, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}
MODELS = Path(__file__).resolve().parent / "models"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str, asset_id: int, digest: str, attempts: int = 40) -> float:
    final = MODELS / name
    if final.exists() and sha256(final) == digest:
        print(f"{name}: already present and verified")
        return 0.0
    part = final.with_suffix(final.suffix + ".part")
    urls = [API_ASSET.format(asset_id), f"{RELEASE}/{name}"]
    started = time.perf_counter()
    for attempt in range(1, attempts + 1):
        url = urls[(attempt - 1) % len(urls)] if attempt > 3 else urls[0]
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "VoiceAI_TTS-downloader", "Accept": "application/octet-stream"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
                if have and resp.status != 206:
                    have = 0  # server ignored the range, start again
                with open(part, "ab" if have else "wb") as out:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            code = getattr(err, "code", None)
            if code == 416:  # range past the end: the .part is already complete
                break
            print(f"  {name}: attempt {attempt} failed ({err}); retrying", flush=True)
            time.sleep(min(30, 2 * attempt))
    else:
        raise SystemExit(f"{name}: gave up after {attempts} attempts")
    elapsed = time.perf_counter() - started
    got = sha256(part)
    if got != digest:
        part.unlink()
        raise SystemExit(f"{name}: SHA-256 mismatch ({got}); partial file removed, run again")
    part.replace(final)
    size = final.stat().st_size
    print(f"{name}: {size / 1e6:.1f} MB in {elapsed:.1f} s, SHA-256 verified", flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(FILES), help="download just these files")
    args = parser.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for name in args.only or FILES:
        total += fetch(name, *FILES[name])
    print(f"total download time: {total:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
