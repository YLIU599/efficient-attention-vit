@echo off
setlocal
REM Optional full clean rerun. This will take much longer than the incremental script.
call scripts\run_gpu_core.bat
call scripts\run_cifar100_quick.bat
call scripts\run_rope2d_extension.bat
call scripts\run_rf_ablation_cifar10.bat
call scripts\run_string_extension_core.bat
