"""Open the local app. Do not start a duplicate sampler if already running."""
from pathlib import Path
import json
import subprocess
import sys
import time
from urllib import request
import webbrowser

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8917/"
client = request.build_opener(request.ProxyHandler({}))


def ready():
    try:
        with client.open(URL+"api/health", timeout=1) as response:
            info = json.load(response)
            return info.get("model") == "word2energy-v1" and info.get("simulator") == "THRML CPU"
    except (OSError, ValueError):
        return False


if ready():
    print("Word2Energy is already running at", URL)
    webbrowser.open(URL)
else:
    print("Loading Word2Energy v1 and checking THRML on CPU...")
    server = subprocess.Popen([sys.executable, "-B", "-u", "app.py"], cwd=HERE)
    try:
        while server.poll() is None:
            if ready():
                print("Open", URL, "and keep this window open. Press Ctrl+C to stop.")
                webbrowser.open(URL)
                break
            time.sleep(.4)
        sys.exit(server.wait())
    except KeyboardInterrupt:
        if server.poll() is None:
            server.terminate()
            server.wait()

