@echo off
title Self-Retraining Vision Agent - Frontend
set "PATH=%LOCALAPPDATA%\Programs\nodejs;%PATH%"
cd /d "%~dp0frontend"
npm.cmd run dev
