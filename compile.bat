@echo off
echo === VectorDB Java — Compile ===

REM Check Java is installed
java -version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Java not found!
    echo Download Java 11+ from https://adoptium.net
    pause
    exit /b 1
)

REM Check version is 11+
for /f "tokens=3" %%g in ('java -version 2^>^&1 ^| findstr /i "version"') do (
    set JAVA_VER=%%g
)
echo Java found: %JAVA_VER%

REM Create output directory
if not exist out mkdir out

REM Compile
echo Compiling...
javac -d out src\Main.java

if errorlevel 1 (
    echo.
    echo COMPILE FAILED. Check the error above.
    pause
    exit /b 1
)

echo.
echo ✓ Compiled successfully! Run start.bat to launch.
pause
