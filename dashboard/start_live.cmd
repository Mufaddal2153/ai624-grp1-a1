@echo off
rem Live demo dashboard (http://127.0.0.1:8770): pick a task, run it on the Pi, watch it live.
cd /d "%~dp0.."
start "" http://127.0.0.1:8770
py -3 dashboard\live_server.py
