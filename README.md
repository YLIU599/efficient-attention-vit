# Efficient ViT / Performer / STRING Variants

Final project for IEOR 4540 Data Mining.

This repository compares efficient attention variants inside a compact Vision Transformer backbone for image classification.

## Models

The experiments cover five model variants:

1. **ViT-softmax**  
   Standard Vision Transformer with quadratic softmax self-attention.

2. **Performer**  
   ViT with Performer-style positive random-feature linear attention.

3. **Performer + 2D RoPE**  
   Performer with a lightweight 2D rotary positional encoding.

4. **Performer + Cayley-STRING-style**  
   Performer with a compact Cayley-style structured positional transformation.

5. **Performer + Circulant-STRING-style**  
   Performer with a compact circulant-style structured positional transformation.

The Cayley and Circulant versions are course-project-level implementations. They are not intended to be full reproductions of the original STRING paper codebase.

## Datasets

Experiments were run on:

- MNIST
- Fashion-MNIST
- CIFAR-10
- CIFAR-100

CIFAR-100 uses a reduced 20k/5k train-validation setting for compute control.

## Metrics

For each main experiment, the code records:

- best validation accuracy
- final validation accuracy
- training/evaluation time
- inference latency per image
- number of parameters

Final result tables and figures are saved in `outputs/`.

## Repository structure

```text

|-- train.py
|-- requirements.txt
|-- src/
|   |-- data.py
|   |-- models.py
|   |-- utils.py
|-- scripts/
|-- outputs/
|-- build_fair_summary.py
|-- verify_fair_summary.py
|-- plot_learning_curves.py
|-- summarize_results.py
```

## Setup

Tested on Windows 11 with an NVIDIA RTX 2060 GPU.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check GPU:

```powershell
scripts\check_gpu.bat
```

## Reproducing the final results

The final outputs are already included under `outputs/`.

To rebuild the fair summary tables and learning-curve figures from existing run folders:

```powershell
python build_fair_summary.py
python verify_fair_summary.py
python plot_learning_curves.py
```

Main output files:

```text
outputs/summary_fair_main.csv
outputs/summary_rf_ablation_cifar10.csv
outputs/best_val_accuracy.png
outputs/latency_ms_per_image.png
outputs/train_eval_time_sec.png
outputs/fair_figures/
```

## Main finding

Performer-style attention was competitive with standard ViT, but it was not consistently faster in this small-image setting. The likely reason is that MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 produce relatively short patch-token sequences, so the quadratic cost of softmax attention is not yet the main bottleneck. The positional variants add extra computation, and their accuracy depends more strongly on training budget and tuning.
