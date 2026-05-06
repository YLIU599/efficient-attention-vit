@echo off
REM CIFAR10 reduced version for normal CPU laptops.
python train.py --dataset cifar10 --attention softmax --epochs 3 --batch-size 128 --limit-train 10000 --limit-val 5000 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python train.py --dataset cifar10 --attention performer --epochs 3 --batch-size 128 --limit-train 10000 --limit-val 5000 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python summarize_results.py
