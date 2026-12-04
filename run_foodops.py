"""
Launcher for Food Delivery Time Prediction & Customer Satisfaction Risk Intelligence
Starts the FastAPI server (port 8000) serving both /api/* endpoints and the React dashboard.
"""

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Food Delivery Analytics Dashboard")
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
        target_url = f"http://127.0.0.1:{args.port}"

    print("=" * 64)
    print("  FOOD DELIVERY TIME PREDICTION & SATISFACTION RISK INTELLIGENCE")
    print("=" * 64)
    print(f"  Dashboard URL : {target_url}")
    print(f"  API Docs      : http://127.0.0.1:{args.port}/api/docs")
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
