@echo off
REM CIFAR100 quick coverage run for GPU. Keeps runtime controlled.
python train.py --dataset cifar100 --attention softmax --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto --limit-train 20000 --limit-val 5000
python train.py --dataset cifar100 --attention performer --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto --limit-train 20000 --limit-val 5000
python summarize_results.py
