@echo off
cd /d "%~dp0"
set "PY=dist\A036_Phu\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing Phu kit Python environment
  pause
  exit /b 1
)
"%PY%" -X utf8 -c "import urllib.request,json; assert len(json.load(urllib.request.urlopen('http://127.0.0.1:8766/info',timeout=2))['labels'])==19" 2>nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8766/"
  exit /b 0
)
"%PY%" -X utf8 demo_phu.py --open
if errorlevel 1 pause
