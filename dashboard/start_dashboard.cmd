@echo off
rem Starts the live AI624 A1 dashboard (http://127.0.0.1:8765) and opens it in the default browser.
cd /d "%~dp0.."
start "" http://127.0.0.1:8765
py -3 dashboard\server.py
