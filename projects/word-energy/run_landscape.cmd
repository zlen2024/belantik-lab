@echo off
cd /d "%~dp0"
echo Word2Energy v1 Landscape Explorer
echo Open http://127.0.0.1:8765 in your browser.
echo Press Ctrl+C to stop this local server.
".venv\Scripts\python.exe" -B scripts\w2e_landscape_server.py --port 8765
pause
