<div align="center">

# Domain-Aware Tuberculosis Screening with a LoRA-Adapted Chest X-Ray Foundation Model

**TB screening that holds up at hospitals the model never saw**

[Eunchan Hwang](https://eunchan.dev), Duke University · MICCAI 2026 Workshops (TREAT-MMTB)

<a href="https://papers.miccai.org/miccai-2026-sat/TREAT-MMTB_011.html"><img alt="Paper: MICCAI 2026" src="https://img.shields.io/badge/Paper-MICCAI%202026-0B4F8A?style=flat-square"></a>
<a href="https://papers.miccai.org/miccai-2026-sat/paper/TREAT_MMTB_011.pdf"><img alt="PDF: Open access" src="https://img.shields.io/badge/PDF-Open%20access-B31B1B?style=flat-square"></a>
<a href="https://openreview.net/forum?id=uRjWTUT6Mi"><img alt="OpenReview: Forum" src="https://img.shields.io/badge/OpenReview-Forum-8C1B13?style=flat-square"></a>
<a href="https://treat-mmtb.mi2rl.co/"><img alt="Challenge: TREAT-MMTB" src="https://img.shields.io/badge/Challenge-TREAT--MMTB-555555?style=flat-square"></a>
<a href="https://github.com/danielh325/eunchan_tb/releases/tag/v1.0.0"><img alt="Code: v1.0.0" src="https://img.shields.io/badge/Code-v1.0.0-2E7D32?style=flat-square"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6A1B9A?style=flat-square"></a>

<img src="Task2_0615/Task2/paper/gradcam_3col_1193_3_v2.png" alt="Original X-ray, lung crop and Grad-CAM for a normal case and a TB case" width="80%">

</div>

**In short:** TB classifiers can look near-perfect on their own hospital's X-rays and then fail at another hospital. One frozen chest X-ray model (RAD-DINO) with a small LoRA adapter, trained to ignore scanner differences, scored **F1 0.90 at two hospitals it never saw**. Larger ensembles that won internally did worse there.

**Built with** Python · PyTorch · RAD-DINO · LoRA · Docker · Slurm

## News

- **2026-12-26** · Accuracy, precision and recall now stand next to every F1 score.
- **2026-12-25** · Code release v1.0.0, with saved predictions and a script that checks them against the paper.
- **2026-09-21** · Poster at TREAT-MMTB, MICCAI 2026.

## What is released

- [x] Training, inference and evaluation code for both challenge tasks
- [x] Saved predictions for the internal and external test sets
- [x] `reproduce.py`, which recomputes the paper's external results, with accuracy, precision and recall
- [ ] Trained weights (not in this release)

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

**All four metrics for our model**, at the same threshold:

| Place | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Internal | 0.9996 | 0.9918 | 0.9967 | 0.9859 | 0.9913 |
| Shenzhen | 0.9605 | 0.8958 | 0.9033 | 0.8899 | 0.8966 |
| Montgomery | 0.9737 | 0.9058 | 0.8261 | 0.9828 | 0.8976 |
| TBX11K, all 8,400 images | 0.9085 | 0.6058 | 0.1899 | 0.9613 | 0.3172 |

Precision is the share of its alarms that are TB. Recall is the share of TB it finds. In Montgomery it finds 57 of 58 people with TB, but about one alarm in six is false. TBX11K is the hardest test, see [Limitations](#limitations). For the challenge set only the F1 is reported.

<details>
<summary><b>All four metrics for every model</b></summary>

<br>

| Model | Place | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| RAD-DINO + CheXFound | Internal | 0.9999 | 0.9933 | 0.9989 | 0.9870 | 0.9929 |
| RAD-DINO + CheXFound | Shenzhen | 0.9328 | 0.8338 | 0.8087 | 0.8810 | 0.8433 |
| RAD-DINO + CheXFound | Montgomery | 0.9683 | 0.8188 | 0.7037 | 0.9828 | 0.8201 |
| 5-encoder ensemble | Internal | 0.9998 | 0.9897 | 0.9967 | 0.9815 | 0.9890 |
| 5-encoder ensemble | Shenzhen | 0.8711 | 0.7402 | 0.6981 | 0.8601 | 0.7707 |
| 5-encoder ensemble | Montgomery | 0.9218 | 0.8623 | 0.8421 | 0.8276 | 0.8348 |
| Swin-Tiny | Internal | 0.9989 | 0.9887 | 0.9967 | 0.9793 | 0.9879 |
| Swin-Tiny | Shenzhen | 0.8088 | 0.7356 | 0.7218 | 0.7798 | 0.7496 |
| Swin-Tiny | Montgomery | 0.8703 | 0.7899 | 0.7636 | 0.7241 | 0.7434 |
| DenseNet-121 | Internal | 0.9987 | 0.9871 | 0.9956 | 0.9772 | 0.9863 |
| DenseNet-121 | Shenzhen | 0.7798 | 0.6631 | 0.6226 | 0.8542 | 0.7202 |
| DenseNet-121 | Montgomery | 0.8200 | 0.7246 | 0.6852 | 0.6379 | 0.6607 |
| ConvNeXt-Tiny | Internal | 0.9992 | 0.9866 | 0.9945 | 0.9772 | 0.9857 |
| ConvNeXt-Tiny | Shenzhen | 0.7726 | 0.6752 | 0.6330 | 0.8571 | 0.7282 |
| ConvNeXt-Tiny | Montgomery | 0.8728 | 0.7899 | 0.8919 | 0.5690 | 0.6947 |
| Ours: remove the lung crop | Internal | 0.9996 | 0.9923 | 1.0000 | 0.9837 | 0.9918 |
| Ours: remove the lung crop | Shenzhen | 0.9280 | 0.8520 | 0.8628 | 0.8423 | 0.8524 |
| Ours: remove the lung crop | Montgomery | 0.9526 | 0.8768 | 0.8596 | 0.8448 | 0.8522 |
| Ours: ordinary stratified split | Internal | 0.9999 | 0.9985 | 0.9989 | 0.9978 | 0.9984 |
| Ours: ordinary stratified split | Shenzhen | 0.9706 | 0.9169 | 0.9194 | 0.9167 | 0.9180 |
| Ours: ordinary stratified split | Montgomery | 0.9707 | 0.7826 | 0.6628 | 0.9828 | 0.7917 |
| Ours: light augmentation only | Internal | 0.9999 | 0.9959 | 0.9957 | 0.9957 | 0.9957 |
| Ours: light augmentation only | Shenzhen | 0.9557 | 0.8852 | 0.8672 | 0.9137 | 0.8899 |
| Ours: light augmentation only | Montgomery | 0.9787 | 0.7391 | 0.6196 | 0.9828 | 0.7600 |
| Ours: no domain-generalization augmentation | Internal | 0.9997 | 0.9974 | 0.9978 | 0.9967 | 0.9973 |
| Ours: no domain-generalization augmentation | Shenzhen | 0.9574 | 0.8973 | 0.9558 | 0.8363 | 0.8921 |
| Ours: no domain-generalization augmentation | Montgomery | 0.9793 | 0.7464 | 0.6237 | 1.0000 | 0.7682 |

</details>

Internal and challenge-set F1 scores are the values reported in the paper. `reproduce.py` recomputes accuracy, precision, recall and F1 at the two outside hospitals. The rest comes from the saved results in `Task2_0615/Task2/CSV/master_results_all_models.csv`. Live standings are on the [official leaderboard](https://treat-mmtb.mi2rl.co/).

<details>
<summary><b>What mattered: ablation</b></summary>

<br>

| Change to our model | Shenzhen | Montgomery |
|---|---|---|
| None (ours) | 0.8966 | **0.8976** |
| Remove the lung crop | 0.8524 | 0.8522 |
| Ordinary stratified split instead of leave-one-modality-out | **0.9180** | 0.7917 |
| Light augmentation only | 0.8899 | 0.7600 |
| No domain-generalization augmentation | 0.8921 | 0.7682 |

</details>

## Method

1. **Prepare:** crop to the lungs with a PSPNet segmenter, then even out contrast with CLAHE.
2. **Adapt:** freeze RAD-DINO (ViT-B/14, 518 px) and train a rank-16 LoRA adapter with a linear head.
3. **Generalize:** strong augmentation with random convolutions and Fourier amplitude changes, so the model cannot lean on scanner style.
4. **Validate:** hold out one whole imaging modality (CR, DX, XA or XC) per fold.
5. **Predict:** average the four fold models at a fixed 0.5 threshold.

## Getting started

Check the paper's external results from the saved predictions. You need only Python 3.9 or newer, and it takes a few seconds.

```bash
git clone https://github.com/danielh325/eunchan_tb.git
cd eunchan_tb
python3 reproduce.py    # 11 of 11 rows match the paper
```

<details>
<summary><b>Train the model and run it on your own images</b></summary>

<br>

```bash
conda create -n tb python=3.11 && conda activate tb
pip install -r requirements.txt
```

The original runs used PyTorch 2.5.1 with CUDA 11.8 in Docker (`Task2_0615/Dockerfile_final`). Run these from `Task2_0615/Task2/Code`, with the challenge data in `../Data` and RAD-DINO weights in the folder named by `TASK2_WEIGHTS_DIR`.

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

</details>

<details>
<summary><b>Challenge Task 1: find and outline TB cavities</b></summary>

<br>

Task 1 asks whether a TB cavity is present, and where. The score is `0.7 × accuracy + 0.3 × Dice`. This part is not in the paper.

| Part | Model | Held-out result |
|---|---|---|
| Classification | 4-model ensemble (DenseNet-201, EfficientNetV2-S, ResNet-50D, EVA-X ordinal head) | Accuracy 0.847 · AUC 0.919 |
| Segmentation | 3 frozen-encoder decoders (RAD-DINO, CheXFound, EVA-X), run only on predicted positives | Dice about 0.21–0.23 |

Ground-truth masks from an nnU-Net conversion had been stored transposed relative to the original images, which made test Dice about 5× lower than dev Dice. The overlays that exposed it are in `Task1_0615/Task1/Code/alignment_check*`. See the [Kaggle runbook](kaggle/README.md) to run it.

</details>

## Data

No images are bundled for training. Please follow each dataset's terms.

| Dataset | Used for | Get it |
|---|---|---|
| TREAT-MMTB 2026 | Training and internal validation (9,697 images) | [Challenge site](https://treat-mmtb.mi2rl.co/) |
| Shenzhen and Montgomery | External test | `Task2_0615/Task2/sbatch/fetch_external_validation.sh` |
| TBX11K | External test | `Task2_0615/Task2/sbatch/fetch_tbx11k_full.sh` |
| Mendeley TB | External test | [doi.org/10.17632/8j2g3csprk.2](https://doi.org/10.17632/8j2g3csprk.2) |

## Project structure

```
reproduce.py        check the saved predictions against the paper
Task2_0615/Task2/   TB detection, the paper: Code/, sbatch/, submissions/, CSV/, paper/
Task1_0615/Task1/   cavity classification and segmentation
kaggle/             runbooks for Kaggle GPUs
```

## Limitations

- F1 still drops by about 0.09 at unseen hospitals and 0.16 on the challenge set.
- The model struggles with people who are sick but do not have TB. On all 8,400 TBX11K images, which include 3,800 of them, F1 falls to 0.32 (AUC 0.91): it finds 96 of 100 people with TB, but only 19 of 100 alarms are right. The paper's 0.80 uses a balanced 1,600-image subset.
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

Thanks to the TREAT-MMTB 2026 organizers for the data. This work builds on [RAD-DINO](https://arxiv.org/abs/2401.10815), CheXFound, [LoRA](https://arxiv.org/abs/2106.09685) and [TorchXRayVision](https://github.com/mlmed/torchxrayvision), and follows our earlier paper on [MixStyle for TB screening](https://github.com/danielh325/TB-CNN-model).

## License

[MIT](LICENSE). The third-party files in the `Code/vendor/` folders (CheXFound and EVA-X) keep their own licenses, which are included there.

---

<div align="center">

Questions or bugs? [Open an issue](https://github.com/danielh325/eunchan_tb/issues). If this helped you, a star helps others find it.

**[Eunchan Hwang](https://eunchan.dev)** · BME + CS at Duke<br>
[GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
