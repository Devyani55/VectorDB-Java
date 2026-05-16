@echo off
echo === VectorDB Java — Starting ===

REM Check compiled class exists
if not exist out\Main.class (
    echo ERROR: Not compiled yet. Run compile.bat first!
    pause
    exit /b 1
)

REM Check index.html exists
if not exist index.html (
    echo ERROR: index.html not found in this folder.
    echo Make sure index.html from the original repo is here.
    pause
    exit /b 1
)

echo Starting server...
echo Open http://localhost:8080 in your browser
echo Press Ctrl+C to stop.
echo.

java -cp out Main
pause
