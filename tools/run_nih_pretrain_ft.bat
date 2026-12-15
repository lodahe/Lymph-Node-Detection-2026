@echo off
REM Experiment 2a, headless: NIH pretraining (85 cases) -> 5-fold fine-tuning on our data -> evaluation vs 501.
REM Same code as notebooks\18_nnunet_nih_pretrain_finetune.ipynb. Start from an Anaconda Prompt:  tools\run_nih_pretrain_ft.bat
REM Re-running is safe: finished folds are skipped and an interrupted fold resumes.
cd /d E:\Users\yzh5474\LNDetection_2026
call conda activate lndnnunet
if not exist nnunet\logs mkdir nnunet\logs
echo Starting NIH pretraining + fine-tuning %date% %time%. Log: nnunet\logs\nih_pretrain_ft_run.log
python -u tools\run_nih_pretrain_ft.py >> nnunet\logs\nih_pretrain_ft_run.log 2>&1
echo Finished with exit code %errorlevel% at %date% %time% (see nnunet\logs\nih_pretrain_ft_run.log)
