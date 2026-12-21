@echo off
setlocal
cd /d "%~dp0"
python -B publish_private.py --check
if errorlevel 1 goto done
hf auth whoami
if errorlevel 1 (
    hf auth login
    if errorlevel 1 goto done
)
echo Private model upload: 13 files including weights, vocabulary and source code.
python -B -c "import sys,publish_private as p; sys.argv=['publish_private.py','--publish',input('Enter exact OWNER/word2energy-v1 or press Enter to cancel: ').strip()]; p.main()"
:done
pause

