@echo off
REM SIH AI Surveillance — Windows launcher
REM Uses py -3.11 so the right Python (with all packages) is always picked.

REM Pass all arguments straight through to main.py
py -3.11 main.py %*
