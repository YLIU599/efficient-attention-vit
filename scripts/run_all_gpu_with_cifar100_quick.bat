@echo off
call scripts\run_gpu_core.bat
call scripts\run_cifar100_quick.bat
python summarize_results.py
