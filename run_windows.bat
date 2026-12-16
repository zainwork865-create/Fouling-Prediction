@echo off
rem Starts FoulingAI on this computer. Needs Python 3.12 or newer.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv || goto :fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python -m streamlit run streamlit_app.py
goto :eof
:fail
echo Setup failed. Check that Python 3.12 or newer is installed and added to PATH.
if exist .venv rmdir /s /q .venv
pause
