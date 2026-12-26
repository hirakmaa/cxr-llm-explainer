"""The facts the LLM may use. Everything it says is checked against this object."""
from dataclasses import dataclass

import torch

from .data import to_input
from .gradcam import grad_cam, zone_shares

PNEUMONIA = "pneumonia"
NORMAL = "normal"


@dataclass(frozen=True)
class Evidence:
    label: str
    probability: int  # calibrated pneumonia probability, percent, kept within 1 to 99
    threshold: int  # decision threshold, percent
    confidence: str  # "high", "moderate" or "low"
    zones: tuple  # up to two (zone name, percent of heatmap) pairs, strongest first

    def as_prompt(self):
        zones = "; ".join(f"{name} zone ({share}% of the heatmap)" for name, share in self.zones)
        return (
            f"- classifier result: {self.label}\n"
            f"- pneumonia probability: {self.probability}%\n"
            f"- decision threshold: {self.threshold}%\n"
            f"- confidence: {self.confidence}\n"
            f"- image zones the classifier relied on most: {zones or 'none'}"
        )


def confidence_band(probability, positive):
    """Band for the calibrated probability of the class that was predicted."""
    p = probability if positive else 1 - probability
    return "high" if p >= 0.9 else "moderate" if p >= 0.7 else "low"


def make_evidence(probability, threshold, shares):
    positive = probability >= threshold
    top = sorted(shares.items(), key=lambda item: -item[1])[:2]
    return Evidence(
        label=PNEUMONIA if positive else NORMAL,
        # Rounding must not turn a near-certain score into "0%" or "100%".
        probability=min(99, max(1, round(probability * 100))),
        threshold=round(threshold * 100),
        confidence=confidence_band(probability, positive),
        zones=tuple((name, round(share * 100)) for name, share in top if share >= 0.01),
    )


def analyse(model, meta, images, batch_size=32):
    """Classify uint8 images [N, H, W]. Returns (list of Evidence, heatmaps [N, H, W])."""
    evidence, heatmaps = [], []
    for start in range(0, len(images), batch_size):
        x = to_input(images[start : start + batch_size])
        with torch.no_grad():
            probs = torch.sigmoid(model(x).squeeze(1) / meta["temperature"])
        cams = grad_cam(model, x, probs >= meta["threshold"])
        evidence += [
            make_evidence(float(p), meta["threshold"], zone_shares(cam)) for p, cam in zip(probs, cams)
        ]
        heatmaps.append(cams)
    return evidence, torch.cat(heatmaps).numpy()
