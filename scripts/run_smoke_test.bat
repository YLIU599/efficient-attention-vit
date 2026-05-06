@echo off
REM Fast sanity check. Expected to finish quickly on CPU.
python train.py --dataset mnist --attention softmax --epochs 1 --batch-size 64 --limit-train 2000 --limit-val 1000 --embed-dim 64 --depth 2 --heads 4 --performer-features 32 --num-workers 0
python train.py --dataset mnist --attention performer --epochs 1 --batch-size 64 --limit-train 2000 --limit-val 1000 --embed-dim 64 --depth 2 --heads 4 --performer-features 32 --num-workers 0
python summarize_results.py
