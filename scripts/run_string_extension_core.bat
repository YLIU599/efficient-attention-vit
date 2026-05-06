@echo off
setlocal
REM Incremental high-completeness experiments: Performer + Cayley-STRING and Circulant-STRING.
REM Uses the same compact ViT setting as the earlier GPU core experiments.

python train.py --dataset mnist --attention performer --pos-encoding circulant_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20
python train.py --dataset mnist --attention performer --pos-encoding cayley_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20

python train.py --dataset fashionmnist --attention performer --pos-encoding circulant_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20
python train.py --dataset fashionmnist --attention performer --pos-encoding cayley_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20

python train.py --dataset cifar10 --attention performer --pos-encoding circulant_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20
python train.py --dataset cifar10 --attention performer --pos-encoding cayley_string --epochs 5 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --latency-batches 20

REM CIFAR100 quick: enough for dataset coverage without spending all remaining time.
python train.py --dataset cifar100 --attention performer --pos-encoding circulant_string --epochs 3 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --limit-train 15000 --limit-val 5000 --latency-batches 20
python train.py --dataset cifar100 --attention performer --pos-encoding cayley_string --epochs 3 --batch-size 256 --embed-dim 128 --depth 4 --heads 4 --performer-features 64 --limit-train 15000 --limit-val 5000 --latency-batches 20

python summarize_results.py --outputs-dir outputs --out outputs\summary.csv
