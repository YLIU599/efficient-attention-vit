@echo off
REM Minimal formal MNIST comparison.
python train.py --dataset mnist --attention softmax --epochs 5 --batch-size 128 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python train.py --dataset mnist --attention performer --epochs 5 --batch-size 128 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python summarize_results.py
