"""Test-set metrics for the classifier, plus a deletion test of the heatmaps."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cxr_llm.data import load_split, to_input
from cxr_llm.gradcam import grad_cam
from cxr_llm.model import load_model, predict_logits


def metrics(labels, probs, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, probs >= threshold, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(labels, probs),
        "accuracy": (tp + tn) / len(labels),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }


def bootstrap(labels, probs, threshold, rounds=1000, seed=0):
    """95% percentile intervals, resampling images within each class."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in (0, 1)]
    samples = []
    for _ in range(rounds):
        index = np.concatenate([rng.choice(g, len(g)) for g in groups])
        samples.append(metrics(labels[index], probs[index], threshold))
    return {k: np.percentile([s[k] for s in samples], [2.5, 97.5]).tolist() for k in samples[0]}


def calibration_error(labels, probs, bins=10):
    """Expected calibration error of the pneumonia probability."""
    index = np.minimum((probs * bins).astype(int), bins - 1)
    return sum(
        (index == b).mean() * abs(probs[index == b].mean() - labels[index == b].mean())
        for b in range(bins)
        if (index == b).any()
    )


def blur(x, kernel=31, sigma=10.0):
    axis = torch.arange(kernel) - kernel // 2
    k = torch.exp(-(axis.float() ** 2) / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    pad = torch.nn.functional.pad(x, [kernel // 2] * 4, mode="reflect")
    pad = torch.nn.functional.conv2d(pad, k, groups=3)
    return torch.nn.functional.conv2d(pad, k.transpose(2, 3), groups=3)


def deletion_test(model, images, logits, threshold_logit, fraction=0.2, seed=0):
    """Blur the hottest 20% of each image, or a random block area of the same size.

    If the heatmap marks what the model uses, blurring it should move the logit away
    from the predicted class more than blurring random blocks does.
    """
    rng = torch.Generator().manual_seed(seed)
    x = to_input(images)
    positive = logits >= threshold_logit
    sign = torch.where(positive, 1.0, -1.0)
    cams = torch.cat([grad_cam(model, x[i : i + 32], positive[i : i + 32]) for i in range(0, len(x), 32)])
    # Random maps have the same 7x7 resolution as the heatmaps before upsampling.
    noise = torch.nn.functional.interpolate(
        torch.rand(len(x), 1, 7, 7, generator=rng), size=x.shape[-2:], mode="bilinear"
    ).squeeze(1)
    blurred, drops = blur(x), {}
    for name, score in (("heatmap", cams), ("random", noise)):
        # Rank pixels so that ties cannot enlarge the mask.
        flat = score.flatten(1)
        top = flat.topk(int(fraction * flat.shape[1]), dim=1).indices
        mask = torch.zeros_like(flat).scatter_(1, top, 1.0).view(len(x), 1, *x.shape[-2:])
        changed = predict_logits(model, torch.where(mask.bool(), blurred, x))
        drops[name] = ((logits - changed) * sign).numpy()
    return {
        "images": len(x),
        "blurred_fraction": fraction,
        "mean_logit_drop_heatmap": float(drops["heatmap"].mean()),
        "mean_logit_drop_random": float(drops["random"].mean()),
        "heatmap_larger_share": float((drops["heatmap"] > drops["random"]).mean()),
    }


def main():
    model, meta = load_model()
    images, labels = load_split("test")
    logits = predict_logits(model, to_input(images))
    probs = torch.sigmoid(logits / meta["temperature"]).numpy().astype(float)
    threshold = meta["threshold"]
    threshold_logit = meta["temperature"] * np.log(threshold / (1 - threshold))

    point, interval = metrics(labels, probs, threshold), bootstrap(labels, probs, threshold)
    fpr, tpr, _ = roc_curve(labels, probs)
    result = {
        "test_images": len(labels),
        "threshold": threshold,
        "metrics": {k: {"value": round(float(point[k]), 4), "ci95": [round(v, 4) for v in interval[k]]} for k in point},
        "confusion": dict(zip(("tn", "fp", "fn", "tp"), map(int, confusion_matrix(labels, probs >= threshold).ravel()))),
        "ece": round(float(calibration_error(labels, probs)), 4),
        "ece_without_temperature": round(float(calibration_error(labels, torch.sigmoid(logits).numpy().astype(float))), 4),
        "deletion_test": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in deletion_test(model, images, logits, threshold_logit).items()
        },
        "roc": {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "classifier.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "roc"}, indent=1))


if __name__ == "__main__":
    main()
