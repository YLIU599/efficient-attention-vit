@echo off
REM Recommended final minimal experiment set for a normal Windows laptop.
call scripts\run_mnist_full.bat
call scripts\run_cifar10_quick.bat
python summarize_results.py
