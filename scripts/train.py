"""Fine-tune the classifier, then calibrate it and pick a threshold on validation data.

The test split is never touched here.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cxr_llm.data import load_split, to_input
from cxr_llm.model import BACKBONE, build_model, predict_logits, save_model


def augment(x, rng):
    """Small rotations, shifts, zooms and contrast changes.

    No horizontal flip: it would put the heart on the wrong side.
    """
    n = len(x)
    angle = (torch.rand(n, generator=rng) - 0.5) * 2 * math.radians(10)
    scale = 1 + (torch.rand(n, generator=rng) - 0.5) * 0.2
    shift = (torch.rand(n, 2, generator=rng) - 0.5) * 0.12
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle) * scale
    theta[:, 0, 1] = -torch.sin(angle) * scale
    theta[:, 1, 0] = torch.sin(angle) * scale
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(n, 1, 1, 1, generator=rng) - 0.5) * 0.4
    return x * contrast


def fit_temperature(logits, labels):
    """Temperature scaling (Guo et al., 2017): one scalar, fitted on validation loss."""
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    train_x, train_y = load_split("train")
    val_x, val_y = load_split("validation")
    val_input = to_input(val_x)

    # bfloat16 with channels-last is about four times faster on recent CPUs.
    model = build_model(pretrained=True).to(memory_format=torch.channels_last)
    steps = args.epochs * (len(train_x) // args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps)
    # Pneumonia is about 74% of the training set; weight the classes equally.
    pos_weight = torch.tensor(float((train_y == 0).sum() / (train_y == 1).sum()))

    history, best_auc, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(train_x), generator=rng).numpy()
        batches = len(train_x) // args.batch_size
        for b in range(batches):
            index = order[b * args.batch_size : (b + 1) * args.batch_size]
            x = augment(to_input(train_x[index]), rng).to(memory_format=torch.channels_last)
            y = torch.from_numpy(train_y[index]).float()
            with torch.autocast("cpu", torch.bfloat16):
                logits = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        auc = roc_auc_score(val_y, predict_logits(model, val_input).numpy())
        history.append({"epoch": epoch, "train_loss": round(total / batches, 4), "val_auc": round(float(auc), 4)})
        print(history[-1], f"{time.time() - start:.0f}s", flush=True)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    logits = predict_logits(model, val_input)
    temperature = fit_temperature(logits, torch.from_numpy(val_y).float())
    probs = torch.sigmoid(logits / temperature).numpy()
    # Youden's J: the threshold that maximises sensitivity + specificity on validation.
    fpr, tpr, thresholds = roc_curve(val_y, probs)
    threshold = float(np.clip(thresholds[np.argmax(tpr - fpr)], 0.05, 0.95))

    meta = {
        "backbone": BACKBONE,
        "threshold": round(threshold, 4),
        "temperature": round(temperature, 4),
        "val_auc": round(float(best_auc), 4),
        "training": vars(args),
        "history": history,
    }
    save_model(model, meta)
    print(json.dumps({k: meta[k] for k in ("threshold", "temperature", "val_auc")}))


if __name__ == "__main__":
    main()
