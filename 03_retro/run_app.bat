@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ". '..\..\scripts\activate_ml.ps1'; if (-not (Get-Command streamlit -ErrorAction SilentlyContinue)) { Write-Host 'ERROR: streamlit not found. Run ..\..\scripts\rebuild_venv.ps1 first.' -ForegroundColor Red; Read-Host 'Press Enter to close'; exit 1 }; streamlit run app/app.py; if ($LASTEXITCODE -ne 0) { Write-Host ('Streamlit exited with error code ' + $LASTEXITCODE) -ForegroundColor Red; Read-Host 'Press Enter to close'; exit $LASTEXITCODE }"
if errorlevel 1 pause
