@echo off
REM More expensive. Prefer Colab/GPU if possible.
python train.py --dataset cifar10 --attention softmax --epochs 10 --batch-size 128 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python train.py --dataset cifar10 --attention performer --epochs 10 --batch-size 128 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0
python summarize_results.py
