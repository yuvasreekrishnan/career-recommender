@echo off
echo Activating virtual environment...
call venv\Scripts\activate

echo Starting Career Recommender website...
streamlit run src/app.py

echo.
echo Website stopped. Press any key to exit.
pause
