@echo off
REM GPU rerun for comparable timing. Archive old outputs before using this.
python train.py --dataset mnist --attention softmax --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset mnist --attention performer --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset fashionmnist --attention softmax --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset fashionmnist --attention performer --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset cifar10 --attention softmax --epochs 8 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset cifar10 --attention performer --epochs 8 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python summarize_results.py
