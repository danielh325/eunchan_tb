# TREAT-MMTB 2026 — Tuberculosis Detection & Cavity Segmentation on Chest X-rays

My submission code for the **TREAT-MMTB challenge (MICCAI 2026)**. The challenge has two tasks:

- **Task 1:** classify whether a TB cavity is present on a chest X-ray, and segment it at pixel level. The score is `0.7 × accuracy + 0.3 × Dice`.
- **Task 2:** binary TB detection across imaging domains (CR, DX, XA, XC).

## Results

| Task | Model | Held-out result |
|---|---|---|
| Task 2 – TB detection | RAD-DINO + CheXFound ViT-L/16 (frozen + LoRA), probability-averaged | **F1 0.993 · AUC 0.9999** (1,940 images, checked with the organizers' official evaluator) |
| Task 1 – cavity classification | 4-model ensemble (DenseNet-201, EfficientNetV2-S, ResNet-50D, EVA-X ordinal head) | **Accuracy 0.847 · AUC 0.919** |
| Task 1 – cavity segmentation | 3 frozen-encoder decoders (RAD-DINO, CheXFound, EVA-X), gated by the classifier | Dice ≈ 0.21–0.23 after fixing the label-orientation bug below |

### Task 2 on hospitals the model never saw

F1 at a fixed 0.5 threshold. The challenge submission was chosen before external validation was finished. The paper then recommends a simpler model that does better on both external sites.

| Model | Internal | Shenzhen | Montgomery |
|---|---|---|---|
| **RAD-DINO + LoRA, no mixup (paper's final model)** | 0.991 | **0.897** | **0.898** |
| RAD-DINO + CheXFound (challenge submission) | **0.993** | 0.843 | 0.820 |
| All 5 encoders | 0.989 | 0.771 | 0.835 |

The best internal score did not give the best external score, which is the paper's main point.

## How it works

**Task 2 – TB detection**
- I benchmarked 5 backbones: DenseNet-121, Swin-T, ConvNeXt-T, RAD-DINO and CheXFound.
- Foundation encoders were frozen and adapted with **LoRA**.
- Training used **leave-one-modality-out cross-validation** over the 4 imaging domains, to push the models toward features that generalize across domains.
- Model selection: I scored all 31 subsets of the 5 encoders. The 2-model foundation ensemble beat the full 5-model ensemble, because the CNNs diluted it.
- The decision threshold was fixed at 0.5 before evaluation, so the reported number is not tuned on the test set.
- External validation on Shenzhen and Montgomery, plus Grad-CAM review, showed where the model still fails across domains.

**Task 1 – cavity classification + segmentation**
- Preprocessing: lung cropping, then an ordinal-regression head over a frozen, LoRA-adapted EVA-X encoder.
- Segmentation decoders run only on cases the classifier calls positive, which avoids false-positive masks.
- **Debugging story:** test Dice was about 5× lower than dev Dice. I traced it to ground-truth masks from an nnU-Net conversion that were stored **transposed** relative to the raw DICOMs. I diagnosed it from the dev/test metric gap, from the collapse not changing with threshold, and from probability-map overlays (`Code/alignment_check*`). I wrote the findings up as a checklist in the paper draft.

**Engineering**
- Training ran on a SLURM GPU cluster (`sbatch/`). Submissions were packaged as Docker images (`docker/`, `Dockerfile.submission`).
- `kaggle/` is a self-contained runbook that reproduces the pipeline on Kaggle 2×T4 GPUs.

## Tech stack
Python · PyTorch · timm · LoRA (PEFT) · nnU-Net v2 · segmentation-models-pytorch · TorchXRayVision · SimpleITK · OpenCV · Docker · SLURM

## Repo layout
```
Task1_0615/Task1/   cavity classification + segmentation (Code/, docker/, sbatch/, paper/)
Task2_0615/Task2/   TB detection (Code/, sbatch/, paper/, submissions)
kaggle/             portable Kaggle runbook (see kaggle/README.md)
Code/               evaluation + preprocessing notebooks
```

## Limitations
- Even the paper's final model loses about 0.09 F1 on external hospitals (0.991 internal, about 0.90 external). Domain shift is still the main open problem.
- Most scripts hard-code cluster paths. Use `kaggle/` for a portable run.
