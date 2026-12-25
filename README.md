<div align="center">

# TB Detection & Cavity Segmentation

**Chest X-ray foundation models adapted for tuberculosis, and tested on hospitals they never saw**

<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white">

[Paper (MICCAI 2026)](https://papers.miccai.org/miccai-2026-sat/TREAT-MMTB_011.html) · [Challenge](https://treat-mmtb.mi2rl.co/) · [Portfolio](https://danielh325.github.io/eunchan/)

<img src="Task2_0615/Task2/paper/gradcam_3col_1193_3_v2.png" alt="Original X-ray, lung crop and Grad-CAM for a normal case and a TB case" width="80%">

</div>

## Overview

Code for the **TREAT-MMTB challenge at MICCAI 2026** and the workshop paper *Domain-Aware Tuberculosis Screening with a LoRA-Adapted Chest X-Ray Foundation Model*. The challenge has two tasks:

- **Task 1:** classify whether a TB cavity is present on a chest X-ray, and segment it at pixel level. The score is `0.7 × accuracy + 0.3 × Dice`.
- **Task 2:** binary TB detection across imaging domains (CR, DX, XA, XC).

## Highlights

- **F1 0.99 internally, 0.90 on two outside hospitals and 0.83 on the held-out multi-country challenge set** with one LoRA-adapted RAD-DINO encoder.
- The best internal score did not give the best external score, which is the paper's main point.
- Found and fixed transposed ground-truth masks that made test Dice about 5× lower than dev Dice.

## Results

### Task 2: TB detection

F1 at a fixed 0.5 threshold. The first three columns compare model choices, and the paper recommends the first row.

| Model | Internal | Shenzhen | Montgomery | Challenge set |
|---|---|---|---|---|
| **RAD-DINO + LoRA, no mixup (paper's final model)** | 0.991 | **0.897** | **0.898** | **0.833** |
| RAD-DINO + CheXFound ViT-L/16, probability-averaged | **0.993** | 0.843 | 0.820 | – |
| All 5 encoders | 0.989 | 0.771 | 0.835 | – |

The two-encoder model's internal score (AUC 0.9999, 1,940 images) was checked with the organizers' official evaluator. Challenge-set F1 is the value reported in the paper. For live standings, see the [official leaderboard](https://treat-mmtb.mi2rl.co/).

### Task 1: cavities

| Part | Model | Held-out result |
|---|---|---|
| Classification | 4-model ensemble (DenseNet-201, EfficientNetV2-S, ResNet-50D, EVA-X ordinal head) | **Accuracy 0.847 · AUC 0.919** |
| Segmentation | 3 frozen-encoder decoders (RAD-DINO, CheXFound, EVA-X), gated by the classifier | Dice ≈ 0.21–0.23 after the mask fix below |

## How it works

**Task 2: TB detection**
- Benchmarked 5 backbones: DenseNet-121, Swin-T, ConvNeXt-T, RAD-DINO and CheXFound.
- Froze the foundation encoders and adapted them with **LoRA**.
- Trained with **leave-one-modality-out cross-validation** over the 4 imaging domains, to push the models toward features that generalize.
- Scored all 31 subsets of the 5 encoders. The 2-model foundation ensemble beat the full ensemble internally, because the CNNs diluted it.
- Fixed the decision threshold at 0.5 before evaluation, so the reported number is not tuned on the test set.
- Used external validation on Shenzhen and Montgomery, plus Grad-CAM review, to see where the model still fails.

**Task 1: cavity classification and segmentation**
- Lung cropping, then an ordinal-regression head over a frozen, LoRA-adapted EVA-X encoder.
- Segmentation decoders run only on cases the classifier calls positive, which avoids false-positive masks.
- **Debugging story:** ground-truth masks from an nnU-Net conversion were stored **transposed** relative to the raw DICOMs. The clues were the dev/test gap, a collapse that did not change with threshold, and probability-map overlays (`Code/alignment_check*`).

**Engineering**
- Training ran on a SLURM GPU cluster (`sbatch/`). Submissions were packaged as Docker images (`docker/`, `Dockerfile.submission`).
- `kaggle/` is a self-contained runbook that reproduces the pipeline on Kaggle 2×T4 GPUs.

## Tech stack

Python · PyTorch · timm · LoRA (PEFT) · nnU-Net v2 · segmentation-models-pytorch · TorchXRayVision · SimpleITK · OpenCV · Docker · SLURM

## Getting started

Start with the [Kaggle runbook](kaggle/README.md). It lists every step, its GPU needs and its run time. Most other scripts hard-code cluster paths. The challenge data is not included.

## Project structure

```
Task1_0615/Task1/   cavity classification + segmentation (Code/, docker/, sbatch/, paper/)
Task2_0615/Task2/   TB detection (Code/, sbatch/, paper/, submissions)
kaggle/             portable Kaggle runbook
Code/               evaluation + preprocessing notebooks
```

## Limitations

- The paper's final model still loses about 0.09 F1 on outside hospitals and 0.16 on the challenge set. Domain shift is the main open problem.
- Research code. Not for clinical use.

---

<div align="center">

**Eunchan (Daniel) Hwang** · BME + CS at Duke

[Portfolio](https://danielh325.github.io/eunchan/) · [GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
