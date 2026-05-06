@echo off
REM Random-feature ablation for Performer on CIFAR10.
REM Baseline rf=64 is already included if you ran run_gpu_core.bat.
python train.py --dataset cifar10 --attention performer --pos-encoding learned --epochs 8 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 32 --num-workers 0 --device auto
python train.py --dataset cifar10 --attention performer --pos-encoding learned --epochs 8 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 128 --num-workers 0 --device auto
python summarize_results.py
