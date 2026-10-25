#!/usr/bin/env python3
"""Pinned, CPU-only Qwen voice model probes; never touches the live chat GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ROOT / "manifest.json"


class ProbeError(RuntimeError):
    pass


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ProbeError("Unsupported manifest schema")
    for kind in ("tts", "asr"):
        group = manifest[kind]
        if not re.fullmatch(r"[a-f0-9]{40}", group["revision"]):
            raise ProbeError(f"Invalid {kind} revision")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", group["repo"]):
            raise ProbeError(f"Invalid {kind} repository")
        for role in ("model", "projector"):
            item = group[role]
            if Path(item["filename"]).name != item["filename"]:
                raise ProbeError(f"Unsafe {kind}/{role} filename")
            if not isinstance(item["size"], int) or item["size"] <= 0:
                raise ProbeError(f"Invalid {kind}/{role} size")
            if not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]):
                raise ProbeError(f"Invalid {kind}/{role} SHA-256")
    return manifest


def model_path(kind: str, item: dict) -> Path:
    return ARTIFACTS / "models" / kind / item["filename"]


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, item: dict) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == item["size"]
        and file_digest(path) == item["sha256"]
    )


def download_component(kind: str, manifest: dict) -> None:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise ProbeError("curl is required for resumable downloads")
    group = manifest[kind]
    for role in ("model", "projector"):
        item = group[role]
        path = model_path(kind, item)
        if verify(path, item):
            print(f"{kind}/{role}: already SHA-256 verified")
            continue
        if path.exists():
            raise ProbeError(f"Existing unverified file left untouched: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        url = (
            f"https://huggingface.co/{group['repo']}/resolve/"
            f"{group['revision']}/{item['filename']}?download=true"
        )
        result = subprocess.run(
            [curl, "--location", "--fail", "--retry", "5", "--retry-delay", "3",
             "--continue-at", "-", "--output", str(part), url],
            check=False,
        )
        if result.returncode != 0:
            raise ProbeError(f"Download failed; resumable partial retained: {part}")
        if not verify(part, item):
            raise ProbeError(f"Download hash or size failed; partial retained: {part}")
        part.replace(path)
        print(f"{kind}/{role}: SHA-256 verified ({item['size']} bytes)")


def require_component(kind: str, manifest: dict) -> tuple[Path, Path]:
    group = manifest[kind]
    model = model_path(kind, group["model"])
    projector = model_path(kind, group["projector"])
    for role, path in (("model", model), ("projector", projector)):
        if not verify(path, group[role]):
            raise ProbeError(f"Missing or unverified {kind}/{role}: {path}")
    return model, projector


def binary(name: str) -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        raise ProbeError("LOCALAPPDATA is unavailable")
    path = Path(local) / "InferenceBridge" / "bin" / name
    if not path.is_file():
        raise ProbeError(f"IB binary not found: {path}")
    return path


def tts_smoke(manifest: dict) -> Path:
    model, projector = require_component("tts", manifest)
    output = ARTIFACTS / "results" / "tts-smoke.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary("llama-tts.exe")), "-m", str(model), "--mmproj", str(projector),
        "-p", "Hello from InferenceBridge. This is a local voice test.",
        "--tts-lang", "en", "-o", str(output), "-c", "4096",
        "-ngl", "0", "--no-mmproj-offload", "-n", "160", "-t", "8",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, check=False,
    )
    (output.parent / "tts-smoke.log").write_text(
        result.stdout + "\n" + result.stderr, encoding="utf-8"
    )
    if result.returncode != 0 or not output.is_file():
        raise ProbeError(f"TTS failed ({result.returncode}); inspect tts-smoke.log")
    with wave.open(str(output), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
        channels = wav.getnchannels()
    if duration < 0.2 or channels not in (1, 2):
        raise ProbeError(f"TTS produced invalid WAV: {duration:.2f}s, {channels} channels")
    print(f"TTS produced {duration:.2f}s WAV: {output}")
    return output


def extract_asr_text(stdout: str) -> str:
    match = re.search(r"<asr_text>\s*([^\r\n<]+)", stdout)
    return match.group(1).strip() if match else ""


def asr_smoke(manifest: dict, audio: Path) -> str:
    model, projector = require_component("asr", manifest)
    if not audio.is_file() or audio.suffix.lower() != ".wav":
        raise ProbeError("ASR input must be an existing local WAV file")
    output = ARTIFACTS / "results" / "asr-smoke.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary("llama-mtmd-cli.exe")), "-m", str(model),
        "--mmproj", str(projector), "--audio", str(audio),
        "-p", "Transcribe this audio exactly.",
        "-c", "4096", "-ngl", "0", "--no-mmproj-offload", "-t", "8",
        "-n", "128",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, check=False,
    )
    (output.parent / "asr-smoke.log").write_text(
        result.stdout + "\n" + result.stderr, encoding="utf-8"
    )
    transcript = extract_asr_text(result.stdout)
    if result.returncode != 0 or not transcript:
        raise ProbeError(f"ASR failed ({result.returncode}); inspect asr-smoke.log")
    output.write_text(transcript + "\n", encoding="utf-8")
    print(f"ASR transcript: {transcript}")
    return transcript


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "download", "tts-smoke", "asr-smoke", "roundtrip"))
    parser.add_argument("--component", choices=("tts", "asr", "both"), default="both")
    parser.add_argument("--audio", type=Path)
    args = parser.parse_args()
    try:
        manifest = load_manifest()
        if args.command == "validate":
            print("Voice manifest is valid")
        elif args.command == "download":
            for kind in (("tts", "asr") if args.component == "both" else (args.component,)):
                download_component(kind, manifest)
        elif args.command == "tts-smoke":
            tts_smoke(manifest)
        elif args.command == "asr-smoke":
            if args.audio is None:
                raise ProbeError("--audio is required for asr-smoke")
            asr_smoke(manifest, args.audio)
        else:
            transcript = asr_smoke(manifest, tts_smoke(manifest))
            normalized = re.sub(r"[^a-z0-9]", "", transcript.lower())
            if "hellofrominferencebridge" not in normalized or "localvoicetest" not in normalized:
                raise ProbeError(f"Round trip missed the test phrase: {transcript}")
            print("Voice round trip matched the test phrase")
        return 0
    except (ProbeError, subprocess.TimeoutExpired) as exc:
        print(f"Voice probe failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
