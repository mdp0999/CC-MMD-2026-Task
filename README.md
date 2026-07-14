# mdp0999@CC-MMD 2026: Gated Cross-Attention Fusion of Qwen and CLIP for Cross-Cultural Misogynistic Meme Detection

This repository contains the official implementation of our system for **Task B** of the [Cross-Cultural Misogynistic Meme Detection (CC-MMD) 2026 Grand Challenge](https://www.codabench.org/competitions/14187/), presented at **ICMI 2026**.

We propose **Gated Cross-Attention Fusion (GCAF)**, a multimodal architecture that dynamically balances multilingual textual representations (Qwen) and visual representations (CLIP) on a per-instance basis, for detecting misogynistic memes across Tamil, Malayalam, Chinese, and English, evaluated across multiple cross-cultural annotation settings.

## Overview

Meme understanding requires jointly reasoning over text and image, and misogynistic intent can be encoded asymmetrically across modalities depending on cultural context. Standard fusion strategies (concatenation, simple attention) don't account for this asymmetry. GCAF addresses this with:

- **Multilingual text encoder**: Qwen/Qwen3.5-2B (last 2 layers fine-tuned, rest frozen)
- **Visual encoder**: OpenAI CLIP ViT-L/14 (frozen)
- **Cross-attention fusion**: visual features attend over textual features (multi-head, 8 heads)
- **Adaptive sigmoid gating**: learns a per-instance weight to blend visual and textual representations
- **Imbalance-aware training**: Focal Loss + label smoothing + Weighted Random Sampling + validation-driven threshold tuning

<p align="center">
  <img src="assets/architecture.png" alt="GCAF architecture" width="600"/>
</p>

## Results

Official Task B results across all four language tracks and their annotation cultures:

| Language | Culture | Macro-F1 | Accuracy | Rank |
|---|---|---|---|---|
| Tamil | Original / Irish / Chinese | 0.8287 / 0.8371 / 0.8624 | 0.7671 / 0.7918 / 0.7786 | — |
| **Tamil (Overall)** | | **0.8427** | **0.7792** | **5** |
| Malayalam | Original / Irish / Chinese | 0.9500 / 0.8650 / 0.8950 | 0.9483 / 0.8564 / 0.8899 | — |
| **Malayalam (Overall)** | | **0.9033** | **0.8982** | **6** |
| Chinese | Original / Indian / Irish | 0.9294 / 0.8471 / 0.8529 | 0.9155 / 0.8036 / 0.7974 | — |
| **Chinese (Overall)** | | **0.8765** | **0.8388** | **4** |
| English | Indian / Chinese | 0.7560 / 0.7750 | 0.7484 / 0.7577 | — |
| **English (Overall)** | | **0.7655** | **0.7531** | **5** |

Best result: **0.9500 Macro-F1** on Malayalam (Original annotation setting).

## Repository Structure

```
.
├── configs/                # YAML configs per language/annotation-culture run
├── data/
│   ├── raw/                 # Place downloaded CC-MMD datasets here (not included)
│   └── preprocessing.py     # Tokenization, image resize/normalize, label mapping
├── models/
│   ├── text_encoder.py      # Qwen3.5-2B wrapper + masked mean pooling + projection
│   ├── visual_encoder.py    # CLIP ViT-L/14 wrapper + projection
│   ├── gcaf.py               # Cross-attention + adaptive sigmoid gate fusion module
│   └── classifier.py        # MLP head + temperature-scaled softmax
├── train.py                 # Training loop (Focal Loss, WRS, cosine LR schedule)
├── evaluate.py               # Threshold tuning + Macro-F1 / Accuracy evaluation
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

**Requirements**: Python 3.10+, PyTorch 2.1, HuggingFace Transformers, OpenAI CLIP (via `transformers` or `open_clip`). See `requirements.txt` for pinned versions.

Experiments were originally run on a single NVIDIA RTX 5080 (16GB VRAM).

## Data

This repository does not redistribute the CC-MMD 2026 datasets. Obtain access via the official challenge page and place the files under `data/raw/`:

- Tamil & Malayalam memes — Ponnusamy et al., 2024 (LREC-COLING)
- Chinese memes — Chakravarthi et al., 2025 (LTEDI)
- English memes — Fersini et al., 2022 (SemEval Task 5)

Each dataset includes multiple annotation-culture label sets (e.g., Original, Irish, Chinese, Indian) reflecting different annotator backgrounds for the same memes.

## Usage

**Train** a model for a given language track / annotation culture:
```bash
python train.py --config configs/tamil_original.yaml
```

**Evaluate** on the test split with threshold tuning:
```bash
python evaluate.py --checkpoint checkpoints/tamil_original_best.pt --config configs/tamil_original.yaml
```

Key hyperparameters (see `configs/`):
- Batch size: 16, max epochs: 10 (early stopping on validation Macro-F1)
- AdamW, differential LR: `1e-5` (Qwen layers), `5e-5` (fusion + classification layers)
- Weight decay: 0.01, cosine schedule, 10% warmup
- Focal Loss: γ = 2.0, α = 0.25; label smoothing = 0.1
- Threshold search: 0.25–0.75 on validation Macro-F1

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{manukonda2026gcaf,
  title     = {mdp0999@CC-MMD 2026: Gated Cross-Attention Fusion of Qwen and CLIP for Cross-Cultural Misogynistic Meme Detection},
  author    = {Manukonda, Durga Prasad and Kodali, Rohith Gowtham and Upadhyay, Amit},
  booktitle = {Proceedings of the ICMI 2026 Grand Challenge on Cross-Cultural Misogynistic Meme Detection (CC-MMD)},
  year      = {2026}
}
```

## License

Specify your license here (e.g., MIT, Apache 2.0). Note that any third-party model weights (Qwen, CLIP) remain subject to their respective original licenses.

## Acknowledgements

We thank the CC-MMD 2026 Grand Challenge organizers for the shared task and datasets. Built on top of [Qwen](https://arxiv.org/abs/2309.16609) and [CLIP](https://arxiv.org/abs/2103.00020).
