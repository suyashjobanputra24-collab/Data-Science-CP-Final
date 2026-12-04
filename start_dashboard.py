"""
Food Delivery Analytics Dashboard Launcher
Starts a local web server and automatically opens the dashboard in your default browser.
"""

import http.server
import socketserver
import webbrowser
from pathlib import Path
import os
import sys
import socket

DEFAULT_PORTS = [8080, 8000, 8001, 8501, 8888]
DIRECTORY = Path(__file__).resolve().parent

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def log_message(self, format, *args):
        # Keep terminal clean
        pass

def find_available_port(ports):
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    # Fallback: bind to 0 to let OS choose an open port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]

def main():
    os.chdir(str(DIRECTORY))
    port = find_available_port(DEFAULT_PORTS)
    url = f"http://localhost:{port}/index.html"
    
    print("=" * 60)
    print("  FOOD DELIVERY ANALYTICS — INTERACTIVE WEB DASHBOARD")
    print("=" * 60)
    print(f"  Local URL : {url}")
    print(f"  Serving   : {DIRECTORY}")
    print("  Press Ctrl+C in this terminal to stop the server.")
    print("=" * 60)

    # Open default browser automatically
    webbrowser.open(url)

    # Allow immediate socket reuse
    socketserver.TCPServer.allow_reuse_address = True
    try:
        with socketserver.TCPServer(("", port), CustomHandler) as httpd:
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[OK] Dashboard server stopped.")
    except Exception as e:
        print(f"\n[!] Server error: {e}")

if __name__ == "__main__":
    main()
