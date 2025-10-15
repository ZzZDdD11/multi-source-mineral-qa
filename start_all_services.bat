@echo off
setlocal
title Multi-Source QA Services Launcher

echo Starting services...

rem Activate virtual environment if it exists
if exist .\\venv\\Scripts\\activate.bat (
    echo Activating virtual environment...
    call .\\venv\\Scripts\\activate.bat
) else (
    echo Virtual environment not found, proceeding with system Python.
)

rem Start each service in a new window
echo Starting Unified QA Service (Port 5001)...
start "Unified QA" cmd /k "python -u api/unified_qa.py"

echo Starting Knowledge Graph API Service (Port 5002)...
start "Knowledge Graph API" cmd /k "set PYTHONPATH=E:\multi-source-mineral-qa && python -u api/knowledge_graph_api.py"

echo Starting RAG API Service (Port 5003)...
start "RAG API" cmd /k "python -u api/rag_api.py"

echo Starting Intent Classifier Service (Port 5004)...
start "Intent Classifier" cmd /k "python -u api/intent_classifier.py"

echo.
echo All services have been launched in separate windows.
echo This window can be closed.

endlocal
