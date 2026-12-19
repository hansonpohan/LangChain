@echo off
REM FSC penalty cases -> Pinecone incremental sync (run by Windows Task Scheduler daily)
cd /d "%~dp0"
if not exist data mkdir data
set PYTHONIOENCODING=utf-8
echo ===== %date% %time% start ===== >> data\fsc_crawler.log
langchainenv\Scripts\python.exe -m module.fsc_crawler %* >> data\fsc_crawler.log 2>&1
echo ===== %date% %time% end (exit %errorlevel%) ===== >> data\fsc_crawler.log
