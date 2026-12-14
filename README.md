# SPCCL

Code and category splits for *Zero-Shot Sketch-Based Image Retrieval Based on Semantic Prototypes and Cross-Domain Consensus Learning* by Aimin Dong and Zhenqiu Shu.

Given a sketch from a category unseen during training, SPCCL retrieves photos from the same category. The implementation combines semantic prototype prompts with cross-domain consensus learning.

## Setup

Run all commands from the repository root. Training requires an NVIDIA GPU and a CUDA-enabled build of PyTorch with matching torchvision. The configuration and module imports were checked with Python 3.10, PyTorch 2.7.1 and torchvision 0.22.1.

Install the remaining packages and inspect the four experiment configurations before training.

```bash
python -m pip install -r ex2/requirements.txt
python -m ex2.train_all --dry-run
```

The dry run checks the configuration without loading images or training a model. The first training run downloads the CLIP ViT-B/32 weights unless they are already cached.

## Data

Obtain the benchmark images from their original providers. [dataset_splits.json](dataset_splits.json) lists the training and evaluation categories for each protocol. Preserve the exact class names when preparing the folders. The loader reads the folder names directly.

| Benchmark | Dataset folder | Sketches | Photos |
| --- | --- | --- | --- |
| Sketchy Extended | `sketchy_21` | `.jpg` | `.jpg` |
| Sketchy Extended | `sketchy_25` | `.jpg` | `.jpg` |
| TU-Berlin | `tuberlin_random_1` | `.jpg` | `.jpg` |
| QuickDraw | `quickdraw` | `.png` | `.jpg` |

Each dataset folder follows this layout. The `val` split contains unseen categories, with sketches as queries and photos as the retrieval gallery.

```text
data/<dataset_id>/
├── train/
│   ├── sketch/<seen_class>/
│   └── photo/<seen_class>/
└── val/
    ├── sketch/<unseen_class>/
    └── photo/<unseen_class>/
```

## Training and evaluation

Run one protocol with the settings in [experiment_config.json](ex2/experiment_config.json).

```bash
python -m ex2.train_all --data-root ./data --datasets sketchy_21
```

To run all four protocols, omit `--datasets sketchy_21`. If the data are stored elsewhere, replace `./data` with the directory containing the dataset folders. The runner writes per-epoch results to Excel files under `ex2/result/`.

## Acknowledgments

The implementation includes a modified copy of [OpenAI CLIP](https://github.com/openai/CLIP). See the [CLIP license](ex2/clip/LICENSE) and the [additional software notices](ex2/LICENSE).
