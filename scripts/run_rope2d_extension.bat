@echo off
REM Adds a third model family: Performer + 2D RoPE-style positional encoding.
REM This is a practical positional-encoding extension, not an exact Cayley-STRING/circulant-STRING reproduction.
python train.py --dataset mnist --attention performer --pos-encoding rope2d --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset fashionmnist --attention performer --pos-encoding rope2d --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset cifar10 --attention performer --pos-encoding rope2d --epochs 8 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto
python train.py --dataset cifar100 --attention performer --pos-encoding rope2d --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --num-workers 0 --device auto --limit-train 20000 --limit-val 5000
python summarize_results.py
