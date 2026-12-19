"""Phase 3: score pixel masks against aligned ground truth."""

import math
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from imaging import InkMask

DIBCO_FIELDS = ("f_measure_pct", "pseudo_f_measure_pct", "psnr_db", "drd")


def read_ground_truth(path: Path) -> InkMask:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    if not np.isin(pixels, (0, 255)).all():
        raise ValueError(f"Expected a black-on-white binary ground truth: {path}")
    return pixels == 0


# Compare pixel by pixel to compute the F-measure and PSNR. 
def score_pixels(reference: InkMask, prediction: InkMask) -> dict:
    # Check dimension of ref and pred to compare corresponding pixels
    if reference.shape != prediction.shape:
        raise ValueError(f"Ground truth and prediction differ in size: {reference.shape}, {prediction.shape}.")

    # ~ flips ink and paper for the comparison
    tp = int(np.count_nonzero(reference & prediction)) # True Positive: correctly predicted ink pixels
    fp = int(np.count_nonzero(~reference & prediction)) # False Positive: incorrectly predicted ink pixels (predicted ink but actually paper)
    fn = int(np.count_nonzero(reference & ~prediction)) # False Negative: incorrectly predicted paper pixels (predicted paper but actually ink)
    tn = reference.size - tp - fp - fn # True Negative: correctly predicted paper pixels
    denominator = 2 * tp + fp + fn
    f_measure = 100 * (2 * tp / denominator if denominator else 1.0)
    error_fraction = (fp + fn) / reference.size
    psnr = -10 * math.log10(error_fraction) if error_fraction else math.inf
    # Precision and recall are the two parts of the F-measure. Low precision means extra ink, low recall missed ink.
    precision = 100 * (tp / (tp + fp) if tp + fp else 1.0)
    recall = 100 * (tp / (tp + fn) if tp + fn else 1.0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f_measure_pct": f_measure, "psnr_db": psnr,
            "precision_pct": precision, "recall_pct": recall}


def read_weights(path: Path, shape: tuple[int, ...], kind: str) -> np.ndarray:
    """Read raw BinEvalWeights values from a .dat text file or one array of a .npz archive."""
    if path.suffix.lower() == ".npz":
        # The unified Drive dataset stores both matrices of a page as "recall" and "precision".
        with np.load(path) as archive:
            if kind not in archive.files:
                raise ValueError(f"Missing {kind!r} array in {path}")
            weights = archive[kind].astype(float)
    else:
        weights = np.loadtxt(path)
    if weights.size != math.prod(shape) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"Invalid DIBCO weight matrix for shape {shape}: {path}")
    return weights.reshape(shape)


# Computes a pseudo F-measure and DRD
def score_spatial(reference: InkMask, prediction: InkMask,
                  recall_weights: np.ndarray, precision_weights: np.ndarray) -> dict:
    """Compute the spatial scores using the published DIBCO metric definitions."""
    true_positive = reference & prediction
    missed = reference & ~prediction
    extra = ~reference & prediction
    weighted_tp = (1 + precision_weights[true_positive]).sum()
    weighted_fp = (1 + precision_weights[extra]).sum()
    recall_total = recall_weights[reference].sum()
    recall = recall_weights[true_positive].sum() / recall_total if recall_total else 0.0
    precision = weighted_tp / (weighted_tp + weighted_fp) if weighted_tp + weighted_fp else 0.0
    if not (reference.any() or prediction.any()):
        pseudo_f = 100.0
    else:
        pseudo_f = 200 * recall * precision / (recall + precision) if recall + precision else 0.0

    # Compare each flipped pixel with the ground truth around it. The center
    # contributes zero and out-of-image neighbors contribute zero at the border.
    offsets = np.arange(-2, 3, dtype=float)
    distance = np.hypot(offsets[:, None], offsets[None, :])
    kernel = np.divide(1, distance, out=np.zeros_like(distance), where=distance != 0)
    kernel /= kernel.sum()
    ink_nearby = cv2.filter2D(reference.astype(float), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    paper_nearby = cv2.filter2D((~reference).astype(float), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    distortion = ink_nearby[missed].sum() + paper_nearby[extra].sum()

    # Count complete, nonoverlapping 8 by 8 blocks that contain both ink and paper.
    block_rows, block_cols = (length // 8 for length in reference.shape)
    complete = reference[:block_rows * 8, :block_cols * 8]
    blocks = complete.reshape(block_rows, 8, block_cols, 8)
    foreground_counts = blocks.sum(axis=(1, 3))
    mixed_blocks = np.count_nonzero((foreground_counts > 0) & (foreground_counts < 64))
    drd = distortion / mixed_blocks if mixed_blocks else (math.nan if missed.any() or extra.any() else 0.0)
    return {"pseudo_f_measure_pct": float(pseudo_f), "drd": float(drd)}


def score_official(executable: Path, gt: Path, prediction: Path, recall: Path, precision: Path) -> dict:
    # The benchmark program expects the recall weights before the precision weights.
    result = subprocess.run(
        [str(path.resolve()) for path in (executable, gt, prediction, recall, precision)],
        cwd=executable.resolve().parent, capture_output=True, text=True, errors="replace", timeout=120, check=False
    )
    if result.returncode == 0:
        return parse_official_scores(result.stdout)
    detail = (result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}")[:500]
    raise ValueError(f"DIBCO evaluator failed for {prediction.name}: {detail}")


def parse_official_scores(report: str) -> dict:
    # Releases emit either a semicolon-delimited row or one labeled metric per line.
    number = r"[+-]?(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)"
    for line in report.splitlines():
        values = [value.strip() for value in line.strip().rstrip(";").split(";")]
        if len(values) in (4, 8) and all(re.fullmatch(number, value, re.IGNORECASE) for value in values):
            return dict(zip(DIBCO_FIELDS, map(float, values[:4])))
    labels = (r"F-Measure", r"pseudo F-Measure(?: \(Fps\))?", r"PSNR", r"DRD")
    values = [re.search(rf"^[ \t]*{label}[ \t]*:[ \t]*({number})[ \t]*$", report, re.IGNORECASE | re.MULTILINE)
              for label in labels]
    if all(values):
        return dict(zip(DIBCO_FIELDS, (float(match[1]) for match in values if match is not None)))
    raise ValueError(f"Could not read DIBCO evaluator output: {report.strip()[:500]}")
