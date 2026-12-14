@echo off
setlocal DisableDelayedExpansion
set "bin=%~dp0work\build\hwaoi196608"
set "game=%bin%\hwaoi.exe"
if not exist "%game%" (
    echo Run build.bat first.
    exit /b 2
)
rem A shader the lowering rejects is saved here before the fatal stop (game data: stays local).
if not defined DKB_SHADER_FAILURE_DUMP set "DKB_SHADER_FAILURE_DUMP=%~dp0work\shader-failures"
if /i "%~1"=="--combat" goto combat
"%game%" %*
exit /b %errorlevel%

:combat
if not "%~2"=="" (
    echo Usage: play.bat --combat
    exit /b 2
)
if not defined HWAOI_OUTPUT_RES set "HWAOI_OUTPUT_RES=1920x1080"
if not defined HWAOI_FSR_QUALITY set "HWAOI_FSR_QUALITY=balanced"
if not defined HWAOI_ANTIALIASING set "HWAOI_ANTIALIASING=off"
if not defined HWAOI_UPSCALER set "HWAOI_UPSCALER=bilinear"
if not defined HWAOI_TEMPORAL if exist "%bin%\nvngx_dlss.dll" set "HWAOI_TEMPORAL=dlss"
if not defined HWAOI_TEMPORAL set "HWAOI_TEMPORAL=fsr"
"%game%"
exit /b %errorlevel%
