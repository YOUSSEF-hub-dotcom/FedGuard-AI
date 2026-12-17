"""Launch the FastAPI backend and Streamlit dashboard as one local demo."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _wait_for_api(url: str, process: subprocess.Popen, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.4)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--dashboard-port", type=int, default=8501)
    parser.add_argument("--backend-only", action="store_true")
    parser.add_argument("--dashboard-only", action="store_true")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser tab")
    args = parser.parse_args()
    if args.backend_only and args.dashboard_only:
        parser.error("--backend-only and --dashboard-only are mutually exclusive")

    api_url = f"http://{args.api_host}:{args.api_port}"
    children: list[subprocess.Popen] = []

    def stop_children(*_):
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in reversed(children):
            if child.poll() is None:
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()

    signal.signal(signal.SIGINT, stop_children)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop_children)

    try:
        if not args.dashboard_only:
            backend_cmd = [sys.executable, "-m", "uvicorn", "backend.main:app",
                           "--host", args.api_host, "--port", str(args.api_port)]
            children.append(subprocess.Popen(backend_cmd, cwd=ROOT))
            print(f"[FedGuard] Starting API at {api_url}", flush=True)
            if not args.backend_only and not _wait_for_api(api_url + "/health", children[-1]):
                raise RuntimeError("FastAPI did not become healthy within 30 seconds")
        if not args.backend_only:
            dashboard_cmd = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                             "--server.port", str(args.dashboard_port),
                             "--server.headless", "true" if args.no_browser else "false",
                             "--browser.gatherUsageStats", "false"]
            dashboard_env = os.environ.copy()
            dashboard_env["FEDGUARD_API_URL"] = api_url
            children.append(subprocess.Popen(dashboard_cmd, cwd=ROOT, env=dashboard_env))
            print(f"[FedGuard] Dashboard: http://127.0.0.1:{args.dashboard_port}", flush=True)
        while children and any(child.poll() is None for child in children):
            time.sleep(0.5)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[FedGuard] Demo launch failed: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_children()


if __name__ == "__main__":
    raise SystemExit(main())
