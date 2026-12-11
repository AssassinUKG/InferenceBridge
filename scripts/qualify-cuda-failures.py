"""Opt-in CUDA crash/restart qualification. Uses only owned processes/ports.

OOM/stall error injection belongs to the Rust tests; this script never exhausts
the operator's VRAM on purpose. Python 3.11+ and nvidia-smi are required.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--bridge-url", help="Optional local IB /v1 URL; preserve/unload/restore its idle chat model")
    parser.add_argument("--config", type=Path, default=Path(os.environ.get("LOCALAPPDATA", ".")) / "InferenceBridge/inference-bridge.toml")
    parser.add_argument("--report-dir", type=Path, default=Path(".inference-bridge/cuda-failures") / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    args.llama_server = args.llama_server.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    args.report_dir.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "passed": False, "model": args.model.name,
              "hardware_cases": [], "oom_and_stall_coverage": "Injected protocol failures in the Rust tests; no intentional hardware memory exhaustion"}
    token = os.environ.get("IB_FAILURE_API_KEY")
    if args.bridge_url:
        parsed = urllib.parse.urlsplit(args.bridge_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Qualification only accepts a loopback bridge URL")
        if not token and args.config.is_file():
            token = tomllib.loads(args.config.read_text(encoding="utf-8"))["server"].get("api_key")

    def request(url, body=None, bridge=False, timeout=120):
        headers = {"Content-Type": "application/json"}
        if bridge and token:
            headers["Authorization"] = "Bearer " + token
        req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def gpu():
        completed = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        rows = [line.strip().split(", ") for line in completed.stdout.splitlines() if line.strip()]
        if len(rows) != 1:
            raise RuntimeError("This qualification requires one explicitly selected NVIDIA GPU")
        name, driver, total, used = rows[0]
        return {"name": name, "driver": driver, "total_mb": int(total), "used_mb": int(used)}

    saved = None
    expected_preview = None
    unloaded = False
    processes = []
    handles = []
    try:
        report["device"] = gpu()
        version = subprocess.run([str(args.llama_server), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        report["runtime"] = {"version": (version.stdout + version.stderr).strip()[:4096], "executable_sha256": hashlib.sha256(args.llama_server.read_bytes()).hexdigest()}
        if args.bridge_url:
            status = request(args.bridge_url + "/runtime/status", bridge=True)
            images = request(args.bridge_url + "/images/generations", bridge=True)
            if status.get("active_generation") or status["active_requests"] or status["queued_requests"] or status["model_load_state"] in ("Loading", "Unloading") or images["active_job"] or images["queued_jobs"]:
                raise RuntimeError("IB must be idle before CUDA qualification; no work was interrupted")
            if status["model"]:
                expected_preview = status["last_launch_preview"]
                saved = json.loads((args.config.parent / "model-overrides.json").read_text(encoding="utf-8"))["last_used_launch"]
                if saved["model_name"] != status["model"]:
                    raise RuntimeError("The original model restore snapshot does not match the active model")
                request(args.bridge_url + "/models/unload", {"model": status["model"]}, bridge=True)
                unloaded = True
        device = gpu()
        required = args.model.stat().st_size / 1024**2 * 1.05 + 1536
        if device["total_mb"] - device["used_mb"] < required:
            raise RuntimeError("Insufficient free VRAM for an isolated full-offload qualification")

        def launch(label):
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                port = reserve.getsockname()[1]
            log = (args.report_dir / (label + ".log")).open("wb")
            handles.append(log)
            process = subprocess.Popen([str(args.llama_server), "--model", str(args.model), "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "999", "--ctx-size", "2048", "--parallel", "1", "--jinja", "--reasoning", "off", "--no-warmup"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            processes.append(process)
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Owned CUDA server exited during {label}; see its diagnostic log")
                try:
                    if request(base + "/health", timeout=2).get("status") == "ok":
                        return process, base
                except (OSError, urllib.error.HTTPError):
                    pass
                time.sleep(0.2)
            raise TimeoutError("Owned CUDA server did not become healthy")

        def ready(base):
            response = request(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Reply with exactly READY."}], "max_tokens": 16, "temperature": 0, "reasoning_effort": "none"})
            if not response["choices"][0]["message"].get("content", "").strip():
                raise RuntimeError("CUDA server returned no output")

        owned, base = launch("before-crash")
        ready(base)
        report["hardware_cases"].append("cuda_inference")
        body = {"messages": [{"role": "user", "content": "Write the integers 1 through 500, separated by commas, with no omissions."}], "stream": True, "max_tokens": 1800, "temperature": 0, "reasoning_effort": "none"}
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        got_token = False
        with urllib.request.urlopen(req, timeout=30) as stream:
            for line in stream:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    chunk = json.loads(line[6:])
                    if any(choice.get("delta", {}).get("content") for choice in chunk.get("choices", [])):
                        got_token = True
                        owned.kill()
                        owned.wait(timeout=10)
                        break
        if not got_token:
            raise RuntimeError("No live CUDA stream was available for the owned-process kill")
        report["hardware_cases"].append("mid_stream_process_kill")
        _, base = launch("after-crash")
        ready(base)
        report["hardware_cases"].append("cuda_restart_after_kill")
        report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=15)
        for handle in handles:
            handle.close()
        if unloaded:
            try:
                body = {key: value for key, value in saved["overrides"].items() if value is not None}
                body.update(model=saved["model_name"], context_size=saved["context_size"], force_reload=True)
                loaded = request(args.bridge_url + "/models/load", body, bridge=True, timeout=180)
                if loaded.get("status") != "loaded":
                    raise RuntimeError("Bridge did not confirm the original model was loaded")
                restored = request(args.bridge_url + "/runtime/status", bridge=True)
                for key in ("model_path", "context_size", "reasoning_mode", "reasoning_effort", "cache_type_k", "cache_type_v", "spec_type", "spec_draft_n_max", "mmproj_path", "template_mode", "template_path", "chat_template_kwargs_json"):
                    if restored["last_launch_preview"].get(key) != expected_preview.get(key):
                        raise RuntimeError("Original runtime setting was not restored: " + key)
                report["original_model_restored"] = True
            except Exception as error:
                report["passed"] = False
                report["restore_error"] = str(error)
        (args.report_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
