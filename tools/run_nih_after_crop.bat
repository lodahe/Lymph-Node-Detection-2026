@echo off
REM Waits until "python tools/build_nih_dataset.py crop" has finished, then runs the NIH 5-fold nnU-Net CV
REM (tools/run_nih_cv.py = notebook 17). Start it from an Anaconda Prompt:  tools\run_nih_after_crop.bat
cd /d E:\Users\yzh5474\LNDetection_2026
echo Waiting for the crop to finish (data\meta\nih\coverage.txt), checking every 5 min ...
:wait
if exist data\meta\nih\coverage.txt goto run
timeout /t 300 /nobreak >nul
goto wait
:run
echo crop finished %date% %time%
type data\meta\nih\coverage.txt
call conda activate lndnnunet
if not exist nnunet\logs mkdir nnunet\logs
echo Starting NIH 5-fold training + evaluation %date% %time%. Log: nnunet\logs\nih_cv_run.log
python -u tools\run_nih_cv.py >> nnunet\logs\nih_cv_run.log 2>&1
echo Finished with exit code %errorlevel% at %date% %time% (see nnunet\logs\nih_cv_run.log)
