"""
FoodOps AI — Unified Platform Launcher
Starts the FastAPI backend (port 8000) serving both /api/v1/* REST endpoints
and the compiled React + TypeScript SaaS dashboard (frontend/dist).
Pass --dev to also launch the Vite hot-reload dev server on port 5173.
"""

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch FoodOps AI SaaS Platform")
    parser.add_argument("--dev", action="store_true", help="Also run Vite dev server (port 5173)")
    parser.add_argument("--port", type=int, default=8000, help="Backend port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    os.chdir(str(ROOT))
    vite_proc = None

    if args.dev:
        npm_cmd = "npm.cmd" if sys.platform.startswith("win") else "npm"
        vite_proc = subprocess.Popen([npm_cmd, "run", "dev"], cwd=str(ROOT / "frontend"))
        target_url = "http://localhost:5173"
    else:
        target_url = f"http://localhost:{args.port}"

    print("=" * 64)
    print("  FOODOPS AI — DELIVERY OPERATIONS & INTELLIGENCE PLATFORM")
    print("=" * 64)
    print(f"  Dashboard URL : {target_url}")
    print(f"  API Swagger   : http://localhost:{args.port}/api/docs")
    print("  Press Ctrl+C to stop.")
    print("=" * 64)

    if not args.no_browser:
        webbrowser.open(target_url)

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
            ],
            check=False,
        )
    finally:
        if vite_proc is not None:
            vite_proc.terminate()


if __name__ == "__main__":
    main()
