<div align="center">

# Domain-Aware Tuberculosis Screening with a LoRA-Adapted Chest X-Ray Foundation Model

<a href="https://eunchan.dev"><b>Eunchan Hwang</b></a><br>
Duke University

**MICCAI 2026 Workshops · TREAT-MMTB**

<a href="https://papers.miccai.org/miccai-2026-sat/TREAT-MMTB_011.html"><img alt="Paper: MICCAI 2026" src="https://img.shields.io/badge/Paper-MICCAI%202026-0B4F8A?style=flat-square"></a>
<a href="https://papers.miccai.org/miccai-2026-sat/paper/TREAT_MMTB_011.pdf"><img alt="PDF: Open access" src="https://img.shields.io/badge/PDF-Open%20access-B31B1B?style=flat-square"></a>
<a href="https://openreview.net/forum?id=uRjWTUT6Mi"><img alt="OpenReview: Forum" src="https://img.shields.io/badge/OpenReview-Forum-8C1B13?style=flat-square"></a>
<a href="https://treat-mmtb.mi2rl.co/"><img alt="Challenge: TREAT-MMTB" src="https://img.shields.io/badge/Challenge-TREAT--MMTB-555555?style=flat-square"></a>
<a href="https://github.com/danielh325/eunchan_tb/releases/tag/v1.0.0"><img alt="Code: v1.0.0" src="https://img.shields.io/badge/Code-v1.0.0-2E7D32?style=flat-square&logo=github&logoColor=white"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6A1B9A?style=flat-square"></a>

<img src="Task2_0615/Task2/paper/gradcam_3col_1193_3_v2.png" alt="Original X-ray, lung crop and Grad-CAM for a normal case and a TB case" width="80%">

</div>

**In short:** TB classifiers can look near-perfect on their own hospital's X-rays and then fail at another hospital. One frozen chest X-ray model (RAD-DINO) with a small LoRA adapter, trained to ignore scanner differences, scored **F1 0.90 on two hospitals it never saw**. Larger ensembles that won internally did worse there.

## News

- **2026-12-25** · Code release v1.0.0, with saved predictions and a script that checks them against the paper.
- **2026-09-21** · Poster date at TREAT-MMTB, MICCAI 2026.

## What is released

- [x] Training, inference and evaluation code for both challenge tasks
- [x] Saved per-image predictions for the internal and external test sets
- [x] `reproduce.py`, which recomputes the external results in Tables 2 and 3
- [x] A Kaggle runbook for 2× T4 GPUs
- [ ] Trained weights (not in this release)

## Reproduce the paper's external results

No GPU, no downloads and no packages. It needs only Python 3.9 or newer and takes a few seconds.

```bash
git clone https://github.com/danielh325/eunchan_tb.git
cd eunchan_tb
python3 reproduce.py
```

```
Table Model                      Shenzhen   Paper  Montgomery   Paper
2     RAD-DINO + LoRA (ours)       0.8966  0.8966      0.8976  0.8976
2     RAD-DINO + CheXFound         0.8433  0.8433      0.8201  0.8201
...
11 of 11 rows match the paper.
```

This recomputes the scores from saved predictions. It does not retrain the models.

## Results

F1 at a threshold of 0.5, fixed before evaluation. Shenzhen (662 images) and Montgomery (138 images) were never used in training.

| Model | Internal | Shenzhen | Montgomery | Challenge set |
|---|---|---|---|---|
| **RAD-DINO + LoRA (ours)** | 0.9913 | **0.8966** | **0.8976** | **0.8333** |
| RAD-DINO + CheXFound | **0.9929** | 0.8433 | 0.8201 | – |
| 5-encoder ensemble | 0.9890 | 0.7707 | 0.8348 | – |
| Swin-Tiny | 0.9879 | 0.7496 | 0.7434 | – |
| DenseNet-121 | 0.9863 | 0.7202 | 0.6607 | – |
| ConvNeXt-Tiny | 0.9857 | 0.7282 | 0.6947 | – |

**What mattered (ablation):**

| Change to our model | Shenzhen | Montgomery |
|---|---|---|
| None (ours) | 0.8966 | **0.8976** |
| Remove the lung crop | 0.8524 | 0.8522 |
| Ordinary stratified split instead of leave-one-modality-out | **0.9180** | 0.7917 |
| Light augmentation only | 0.8899 | 0.7600 |
| No domain-generalization augmentation | 0.8921 | 0.7682 |

Internal and challenge-set scores are the values reported in the paper. Live standings are on the [official leaderboard](https://treat-mmtb.mi2rl.co/).

## Method

1. **Prepare:** crop to the lungs with a PSPNet segmenter, then apply CLAHE contrast normalization.
2. **Adapt:** freeze RAD-DINO (ViT-B/14, 518 px) and train a rank-16 LoRA adapter with a linear head.
3. **Generalize:** strong augmentation with random convolutions and Fourier amplitude changes, so the model cannot lean on scanner style.
4. **Validate:** hold out one whole imaging modality (CR, DX, XA or XC) per fold.
5. **Predict:** average the four fold models at a fixed 0.5 threshold.

## Installation

Needed for training and inference only.

```bash
conda create -n tb python=3.11 && conda activate tb
pip install -r requirements.txt
```

The original runs used PyTorch 2.5.1 with CUDA 11.8 in Docker (`Task2_0615/Dockerfile_final`).

## Data

No images are bundled for training. Please follow each dataset's terms.

| Dataset | Used for | Get it |
|---|---|---|
| TREAT-MMTB 2026 | Training and internal validation (9,697 images) | [Challenge site](https://treat-mmtb.mi2rl.co/) |
| Shenzhen and Montgomery | External test | `Task2_0615/Task2/sbatch/fetch_external_validation.sh` |
| TBX11K | External test | `Task2_0615/Task2/sbatch/fetch_tbx11k_full.sh` |
| Mendeley TB | External test | [doi.org/10.17632/8j2g3csprk.2](https://doi.org/10.17632/8j2g3csprk.2) |

## Training and inference

Run from `Task2_0615/Task2/Code`, with the challenge data in `../Data` and RAD-DINO weights in the folder named by `TASK2_WEIGHTS_DIR`.

```bash
# 1. Crop to the lungs
python preprocess.py --in-dir ../Data/train --out-dir ../Data/Preprocessed/train_images --lung-crop

# 2. Train the paper's model (one fold per imaging modality)
python train_task2.py --encoder rad_dino --csv ../Data/train.csv \
    --image-dir ../Data/Preprocessed/train_images/ch0 \
    --fold-mode leave_one_modality_out --aug-strength strong --domain-mixup-alpha 0 \
    --epochs 15 --out-dir ../checkpoints

# 3. Predict and score
python predict_task2.py --ckpt-dir ../checkpoints --encoders rad_dino \
    --csv <test.csv> --image-dir <lung-cropped images> --out predictions.csv --score
```

No cluster? Use the [Kaggle steps for this task](kaggle/task2/RUN_KAGGLE.md).

<details>
<summary><b>Challenge Task 1: cavity classification and segmentation</b></summary>

<br>

Task 1 asks whether a TB cavity is present, and where. The score is `0.7 × accuracy + 0.3 × Dice`. This part is not in the paper.

| Part | Model | Held-out result |
|---|---|---|
| Classification | 4-model ensemble (DenseNet-201, EfficientNetV2-S, ResNet-50D, EVA-X ordinal head) | Accuracy 0.847 · AUC 0.919 |
| Segmentation | 3 frozen-encoder decoders (RAD-DINO, CheXFound, EVA-X), run only on predicted positives | Dice about 0.21–0.23 |

Ground-truth masks from an nnU-Net conversion had been stored transposed relative to the original images, which made test Dice about 5× lower than dev Dice. The overlays that exposed it are in `Task1_0615/Task1/Code/alignment_check*`. See the [Kaggle runbook](kaggle/README.md) to run it.

</details>

## Repository structure

```
reproduce.py        check the saved predictions against the paper
Task2_0615/Task2/   TB detection, the paper: Code/, sbatch/, submissions/, CSV/, paper/
Task1_0615/Task1/   cavity classification and segmentation
kaggle/             runbooks for Kaggle GPUs
```

## Limitations

- F1 still drops by about 0.09 at unseen hospitals and 0.16 on the challenge set.
- The model struggles with people who are sick but do not have TB. On all 8,400 TBX11K images, which include 3,800 of them, F1 falls to 0.32 (AUC 0.91). The paper's 0.80 uses a balanced 1,600-image subset.
- Research code. Not for clinical use.

## Citation

```bibtex
@InProceedings{HwaEun_DomainAware_MICCAISAT2026,
  author    = {Hwang, Eunchan},
  title     = {{Domain-Aware Tuberculosis Screening with a LoRA-Adapted Chest X-Ray Foundation Model}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 17265}
}
```

## Acknowledgements

Thanks to the TREAT-MMTB 2026 organizers for the data. This work builds on [RAD-DINO](https://arxiv.org/abs/2401.10815), CheXFound, [LoRA](https://arxiv.org/abs/2106.09685) and [TorchXRayVision](https://github.com/mlmed/torchxrayvision). It follows our earlier paper on [MixStyle for TB screening](https://github.com/danielh325/TB-CNN-model).

## License

The code is released under the [MIT License](LICENSE). The third-party files in the `Code/vendor/` folders (CheXFound and EVA-X) keep their own licenses, which are included there.

## Contact

Questions and bug reports are welcome in [Issues](https://github.com/danielh325/eunchan_tb/issues), or email [eunchan.hwang@duke.edu](mailto:eunchan.hwang@duke.edu). If this work helps yours, a star helps other people find it.

---

<div align="center">

**Eunchan (Daniel) Hwang** · BME + CS at Duke

[Portfolio](https://eunchan.dev) · [GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
