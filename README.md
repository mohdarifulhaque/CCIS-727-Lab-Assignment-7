# Lab Assignment 7: Image–Text Alignment and Prompting with CLIP

Zero-shot classification of a fixed, seeded set of 100 CIFAR-10 test images (10 per class) with the frozen OpenAI CLIP **ViT-B/32**. The run compares two fixed prompt formats on identical image embeddings:

* **A:** class name only (`dog`)
* **B:** `a photo of a {class}.` (`a photo of a dog.`)

Inference only. There is no training, fine-tuning, paid API, or GPU.

## Contents
| File | Purpose |
|---|---|
| `CLIP_ZeroShot_Lab7.ipynb` | **Executed notebook with outputs.** Covers seeded selection, the frozen CLIP pipeline, shapes, the cosine example, the A/B comparison, confusion matrices, paired counts, and the 5-image inspection. |
| `report/Lab7_CLIP_Report.pdf` | PDF analysis report: setup, results tables, figures, and the analysis linked to *Vision Language Models.pdf*. |
| `analysis.md` | Analysis text used in the PDF. |
| `build_report.py` | Rebuilds the PDF from `outputs/` and `analysis.md`. |
| `make_notebook.py` | Generates the (unexecuted) notebook source. Only needed to recreate it. |
| `outputs/selected_indices.csv` / `.npy` | The 100 selected CIFAR-10 test indices and labels. |
| `outputs/per_image_predictions.csv` | One row per image: `dataset_index, true_class, pred_A, pred_B, correct_A, correct_B`. |
| `outputs/comparison_table.csv`, `confusion_A.csv`, `confusion_B.csv` | Per-class / overall accuracy and the labelled 10×10 confusion matrices. |
| `outputs/inspection_top3.csv` | Top-3 classes and cosine similarities for the 5 inspected images, under both conditions. |
| `outputs/prompts.json`, `outputs/results.json` | The fixed prompts; all metrics plus environment and configuration. |
| `outputs/scores_A.npy`, `scores_B.npy`, `image_embeddings.pt` | The 100×10 cosine matrices and the cached 100×512 image embeddings (small). |
| `outputs/figures/*.png` | Example grid, confusion matrices, and inspection figure. |

The CIFAR-10 download (`data/`) and the CLIP weights (cached in `~/.cache/clip`) are **not** included.

## Setup and run
```bash
cd Assignment7
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CLIP_ZeroShot_Lab7.ipynb   # or open it and Run All
python build_report.py                                                         # rebuilds report/Lab7_CLIP_Report.pdf
```
* On first run, CIFAR-10 (~170 MB, from `www.cs.toronto.edu`) is downloaded to `data/`, and the ViT-B/32 weights (~340 MB, from `openaipublic.azureedge.net`) to `~/.cache/clip`.
* Inference runs on the CPU (`DEVICE = "cpu"`) and takes about a minute.
* Configuration: seed 727, 10 images/class, batch size 20, checkpoint `ViT-B/32`, and the checkpoint's own preprocessing (Resize 224 bicubic → CenterCrop 224 → Normalize). The versions and hardware of the submitted run are printed in the notebook and stored in `outputs/results.json`.
* The test images are selected from labels alone, before the model is loaded. The prompts are fixed in code and were never tuned on this set.

## Sources
* OpenAI CLIP repository: https://github.com/openai/CLIP. Model loading, `clip.tokenize`, `encode_image`/`encode_text` and the normalise + dot-product zero-shot recipe are adapted from its README "Zero-Shot Prediction" example. The changes are batched cached image embeddings, two fixed prompt sets, argmax on the cosine matrix, and the paired evaluation code.
* Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision*.
* Bandaru, R. (2025), *Vision Language Models* (course reading).
* Krizhevsky (2009), CIFAR-10.
