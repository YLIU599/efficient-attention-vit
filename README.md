# Efficient attention in a compact Vision Transformer

Does replacing softmax self-attention with Performer's linear-time attention, and adding rotation-based position encodings, help a small Vision Transformer on small images? This repository implements five attention variants from scratch in PyTorch inside one compact ViT and compares them under the same training budget on MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100, measuring accuracy, training time and inference latency.

## Variants

| Variant | Attention | Position information |
|---|---|---|
| ViT-softmax | Standard quadratic softmax attention | Learned absolute embeddings |
| Performer | FAVOR+ positive random features (linear in sequence length) | Learned absolute embeddings |
| Performer + 2D RoPE | FAVOR+ | Rotary encoding applied separately along patch rows and columns |
| Performer + Cayley-STRING-style | FAVOR+ | Learned rotation built from a Cayley transform of a skew-symmetric generator |
| Performer + Circulant-STRING-style | FAVOR+ | Learned rotation with a circulant structure |

All variants share the same backbone (4 layers, embedding size 128, 4 heads, patch size 4, so 49 tokens for 28x28 images and 64 for 32x32) and roughly 0.53 to 0.57 million parameters. Implementations are in [`src/models.py`](src/models.py). The STRING-style encodings are compact versions written for this comparison, not a reproduction of the original STRING code.

## Results

Best validation accuracy (one seed; 5 epochs, 8 for CIFAR-10; CIFAR-100 uses a reduced 20k / 5k train / validation split):

| Variant | MNIST | Fashion-MNIST | CIFAR-10 | CIFAR-100 |
|---|---|---|---|---|
| ViT-softmax | 93.3% | 83.2% | **60.5%** | 14.9% |
| Performer | 94.7% | 85.7% | 59.9% | 15.3% |
| Performer + 2D RoPE | **95.9%** | **85.9%** | 58.5% | **16.6%** |
| Performer + Cayley-STRING-style | 91.9% | 84.0% | 58.2% | 15.1% |
| Performer + Circulant-STRING-style | 75.6% | 81.4% | 56.1% | 13.5% |

Inference latency per image (ms, GPU, batch inference):

| Variant | MNIST | Fashion-MNIST | CIFAR-10 | CIFAR-100 |
|---|---|---|---|---|
| ViT-softmax | 0.157 | 0.161 | 0.216 | 0.167 |
| Performer | 0.168 | 0.168 | 0.204 | 0.191 |
| Performer + 2D RoPE | 0.178 | 0.187 | 0.197 | 0.197 |
| Performer + Cayley-STRING-style | 0.236 | 0.229 | 0.262 | 0.263 |
| Performer + Circulant-STRING-style | 0.177 | 0.178 | 0.196 | 0.196 |

Random-feature ablation on CIFAR-10 (Performer): 32 features 59.5%, 64 features 59.9%, 128 features 59.6%.

![Best validation accuracy by variant](outputs/best_val_accuracy.png)
![Inference latency by variant](outputs/latency_ms_per_image.png)

Learning curves: [CIFAR-10 accuracy](outputs/fair_figures/cifar10_val_accuracy_curve.png), [CIFAR-10 loss](outputs/fair_figures/cifar10_training_loss_curve.png), [Fashion-MNIST accuracy](outputs/fair_figures/fashionmnist_val_accuracy_curve.png).

## What the results say

- **Performer was competitive with softmax attention** (higher on three datasets, 0.6 points lower on CIFAR-10) **but not faster.** With 49 to 64 tokens per image, the quadratic cost of softmax attention is small, and the random-feature projection adds its own work. Linear attention pays off at sequence lengths these images do not reach.
- **2D RoPE was the most useful addition**, giving the best accuracy on MNIST, Fashion-MNIST and CIFAR-100 for a small latency cost.
- **The STRING-style encodings did not help at this budget.** The Cayley version was also the slowest; the circulant version trained poorly on MNIST. Both add learned structure that a 5 to 8 epoch budget may not be enough to fit.
- The number of random features (32 to 128) barely changed CIFAR-10 accuracy.

## Limitations

Each configuration was trained once (one seed) for a few epochs, so differences of about one point are within run-to-run noise and the conclusions are indicative. Models are small and CIFAR accuracy is far from the state of the art by design; the point is a controlled comparison of attention and position encodings under the same budget.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --dataset cifar10 --attention performer --pos-encoding rope2d --epochs 8
```

Per-run outputs (metrics and training logs) are in `outputs/<run>/`. The summary tables and figures above are rebuilt from them with:

```bash
python build_fair_summary.py && python verify_fair_summary.py && python plot_learning_curves.py
```

`scripts/*.bat` contain the exact Windows commands used for each experiment group (tested on an RTX 2060).

## Code map

| File | Contents |
|---|---|
| `src/models.py` | Patch embedding, softmax and FAVOR+ attention, 2D RoPE, Cayley- and Circulant-STRING-style encodings, ViT |
| `src/data.py` | Dataset loading and the reduced CIFAR-100 split |
| `train.py` | Training, evaluation, latency measurement, metrics export |
| `build_fair_summary.py`, `verify_fair_summary.py` | Select runs that follow the shared protocol and check the summary |

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.
- Choromanski et al., *Rethinking Attention with Performers*, ICLR 2021.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.
- Schenck et al., *Learning the RoPEs: Better 2D and 3D Position Encodings with STRING*, 2025.
