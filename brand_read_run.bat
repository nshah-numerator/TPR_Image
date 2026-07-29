@echo off
setlocal
cd /d "C:\TPRimage"
"C:\Program Files\python\python.exe" "C:\TPRimage\brand_read_v2.py" >> "C:\TPRimage\brand_read.log" 2>&1
endlocal
exit /b %ERRORLEVEL%