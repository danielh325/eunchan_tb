#!/usr/bin/env python3
"""Recompute the external F1 scores in Tables 2 and 3 of the paper from the saved predictions,
and show accuracy, precision and recall next to them.

    python reproduce.py

No GPU, no downloads and no packages needed. Exits with an error if any score differs
from the published value.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "Task2_0615" / "Task2"
SUBMISSIONS = ROOT / "submissions" / "submission_{name}_{site}.csv"
BASELINES = ROOT / "archive" / "submission_ext_raw" / "submission_ext_{site}_baseline_{name}.csv"
THRESHOLD = 0.5  # fixed before evaluation, as in the paper

# (table, model, file pattern, runs whose probabilities are averaged, Shenzhen F1, Montgomery F1)
PUBLISHED = [
    (2, "RAD-DINO + LoRA (ours)", SUBMISSIONS, ["dgablation_strong_aug_no_mixup"], 0.8966, 0.8976),
    (2, "RAD-DINO + CheXFound", BASELINES, ["rad_dino", "chexfound_vitl16"], 0.8433, 0.8201),
    (2, "Swin-Tiny", BASELINES, ["swin_tiny"], 0.7496, 0.7434),
    (2, "DenseNet-121", BASELINES, ["densenet121"], 0.7202, 0.6607),
    (2, "ConvNeXt-Tiny", BASELINES, ["convnext_tiny"], 0.7282, 0.6947),
    (2, "CheXFound", SUBMISSIONS, ["chexfound_glori"], 0.6455, 0.6554),
    (2, "5-encoder ensemble", BASELINES,
     ["rad_dino", "chexfound_vitl16", "swin_tiny", "densenet121", "convnext_tiny"], 0.7707, 0.8348),
    (3, "no lung crop", SUBMISSIONS, ["dgablation_no_crop"], 0.8524, 0.8522),
    (3, "no LOMO (stratified)", SUBMISSIONS, ["dgablation_stratified_fold"], 0.9180, 0.7917),
    (3, "no DG (fold only)", SUBMISSIONS, ["dgablation_no_dg"], 0.8921, 0.7682),
    (3, "light augmentation only", SUBMISSIONS, ["dgablation_light_aug_no_mixup"], 0.8899, 0.7600),
]


def read_probabilities(path):
    with open(path, newline="") as f:
        return {row["new_id"]: float(row["prob_tb"]) for row in csv.DictReader(f)}


def four_metrics(pattern, names, site):
    """Accuracy, precision, recall and F1 at the fixed threshold."""
    runs = [read_probabilities(str(pattern).format(name=n, site=site)) for n in names]
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError(f"{names} do not cover the same {site} images")
    tp = fp = fn = 0
    for image in runs[0]:
        has_tb = image.endswith("_1")  # NLM file names end in _1 for TB and _0 for normal
        flagged = sum(run[image] for run in runs) / len(runs) >= THRESHOLD
        tp += has_tb and flagged
        fp += flagged and not has_tb
        fn += has_tb and not flagged
    total = len(runs[0])
    return (total - fp - fn) / total, tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)


def main():
    print(f"{'Table':<6}{'Model':<26}{'Place':<12}{'Accuracy':>9}{'Precision':>11}{'Recall':>8}{'F1':>8}{'Paper F1':>10}")
    mismatches = 0
    for table, model, pattern, names, *published in PUBLISHED:
        row_ok = True
        for site, paper_f1 in zip(("shenzhen", "montgomery"), published):
            accuracy, precision, recall, f1 = four_metrics(pattern, names, site)
            ok = abs(f1 - paper_f1) < 5.1e-5
            row_ok &= ok
            print(f"{table:<6}{model:<26}{site.title():<12}{accuracy:>9.4f}{precision:>11.4f}{recall:>8.4f}"
                  f"{f1:>8.4f}{paper_f1:>10.4f}{'' if ok else '  MISMATCH'}")
        mismatches += not row_ok
    print(f"\n{len(PUBLISHED) - mismatches} of {len(PUBLISHED)} rows match the paper.")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
