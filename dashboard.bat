@echo off
REM SIH AI Surveillance — Dashboard launcher
REM Uses py -3.11 so the right Python (with Streamlit) is always picked.

py -3.11 -m streamlit run modules\dashboard\app.py %*
