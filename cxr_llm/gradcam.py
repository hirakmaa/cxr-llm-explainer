"""Grad-CAM (Selvaraju et al., 2017) for the predicted class, summarised by image zone."""
import torch
import torch.nn.functional as F

# Zones use image sides, not patient sides, because orientation is not recorded in the data.
ROWS = ("upper", "middle", "lower")
COLUMNS = ("left", "right")
ZONES = tuple(f"{row} {column}" for row in ROWS for column in COLUMNS)


def grad_cam(model, x, positive):
    """Heatmaps [N, H, W] in [0, 1] that support the predicted class.

    `positive` is a bool tensor [N]. The model has one logit, so evidence for "normal"
    is evidence that pushes that logit down.
    """
    store = {}
    hook = model.layer4.register_forward_hook(lambda module, inputs, output: store.update(a=output))
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True)).squeeze(1)
            sign = torch.where(positive, 1.0, -1.0)
            (gradient,) = torch.autograd.grad((logits * sign).sum(), store["a"])
    finally:
        hook.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["a"]).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    peak = cam.amax(dim=(1, 2), keepdim=True)
    return torch.where(peak > 0, cam / peak.clamp_min(1e-12), torch.zeros_like(cam))


def zone_shares(cam):
    """Share of one heatmap [H, W] in each of the six zones; sums to 1, or all 0 if empty."""
    height, width = cam.shape
    total = float(cam.sum())
    shares = {}
    for r, row in enumerate(ROWS):
        for c, column in enumerate(COLUMNS):
            part = cam[
                r * height // 3 : (r + 1) * height // 3, c * width // 2 : (c + 1) * width // 2
            ]
            shares[f"{row} {column}"] = float(part.sum()) / total if total > 0 else 0.0
    return shares
