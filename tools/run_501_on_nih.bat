@echo off
REM External test, headless: the five Dataset501 nnU-Net models (+ ensemble) on the NIH CT Lymph Nodes data.
REM Same code as notebooks\19_nnunet_501_on_nih.ipynb. Start from an Anaconda Prompt:  tools\run_501_on_nih.bat
REM Re-running is safe: cases already evaluated are skipped.
cd /d E:\Users\yzh5474\LNDetection_2026
call conda activate lndnnunet
if not exist nnunet\logs mkdir nnunet\logs
echo Starting 501-on-NIH test %date% %time%. Log: nnunet\logs\run_501_on_nih.log
python -u tools\run_501_on_nih.py >> nnunet\logs\run_501_on_nih.log 2>&1
echo Finished with exit code %errorlevel% at %date% %time% (see nnunet\logs\run_501_on_nih.log)
