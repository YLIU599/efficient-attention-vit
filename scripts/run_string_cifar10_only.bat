@echo off
setlocal
python train.py --dataset cifar10 --attention performer --pos-encoding circulant_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20
python train.py --dataset cifar10 --attention performer --pos-encoding cayley_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20
python summarize_results.py --outputs-dir outputs --out outputs\summary.csv
