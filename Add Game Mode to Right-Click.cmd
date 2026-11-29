@echo off
rem Adds "Play in Game mode" to the right-click menu of video files for this Windows user.
rem Run it again after moving this folder. Run it with "remove" to take the entry away.
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0runtime\work-python\Scripts\pythonw.exe"
if /i "%~1"=="remove" goto remove
if not exist "%PYTHON%" (
    echo Run "Set Up RIFE.cmd" first.
    pause
    exit /b 1
)
for %%e in (.mkv .mp4 .m4v .mov .avi .webm .ts .m2ts .wmv) do (
    reg add "HKCU\Software\Classes\SystemFileAssociations\%%e\shell\RIFEGameMode" /ve /d "Play in Game mode" /f >nul
    reg add "HKCU\Software\Classes\SystemFileAssociations\%%e\shell\RIFEGameMode" /v Icon /d "%~dp0runtime\mpv\mpv.exe" /f >nul
    reg add "HKCU\Software\Classes\SystemFileAssociations\%%e\shell\RIFEGameMode\command" /ve /d "\"%PYTHON%\" \"%~dp0app.py\" --game \"%%1\"" /f >nul
)
echo Right-click a movie and choose "Play in Game mode".
echo On Windows 11 it is under "Show more options" (or Shift+right-click).
pause
exit /b 0

:remove
rem Also deletes the file-type keys this script created, but only when nothing else is in them.
powershell -NoProfile -Command "foreach ($e in '.mkv','.mp4','.m4v','.mov','.avi','.webm','.ts','.m2ts','.wmv') { $k = 'HKCU:\Software\Classes\SystemFileAssociations\' + $e; Remove-Item ($k + '\shell\RIFEGameMode') -Recurse -ErrorAction SilentlyContinue; foreach ($p in ($k + '\shell'), $k) { if ((Test-Path $p) -and -not (Get-ChildItem $p) -and -not (Get-Item $p).Property) { Remove-Item $p } } }"
echo Removed "Play in Game mode" from the right-click menu.
pause
