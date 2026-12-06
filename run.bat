@echo off
cd /d %~dp0
echo Burun Simulasyonu: http://localhost:8000
.venv\Scripts\python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
