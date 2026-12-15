@echo off
setlocal
cd /d "%~dp0"
echo ==============================================
echo   LUXE HOTEL - RESERVATION INTELLIGENCE V4
echo ==============================================
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
