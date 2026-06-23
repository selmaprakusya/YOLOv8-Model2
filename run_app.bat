@echo off
echo Installing requirements...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo Starting SolarGuard AI...
streamlit run app.py
pause
