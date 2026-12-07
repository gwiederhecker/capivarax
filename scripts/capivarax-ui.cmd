@echo off
rem Start the capivarax browser UI inside WSL from Windows (double-click, or run from cmd/PowerShell).
rem Assumes the default WSL distribution and the repository at ~/capivarax (scripts/install_linux.sh).
rem Keep this window open while you use the UI; close it (or press Ctrl+C) to stop the server.
wsl.exe -- bash -lc "~/capivarax/scripts/capivarax-ui %*"
