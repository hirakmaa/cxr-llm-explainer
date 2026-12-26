"""The image model: an ImageNet-pretrained ResNet-18 with one output logit."""
import json
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file, save_file

BACKBONE = "resnet18.a1_in1k"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models"


def build_model(pretrained=False):
    return timm.create_model(BACKBONE, pretrained=pretrained, num_classes=1)


def save_model(model, meta, directory=DEFAULT_DIR):
    """Save half-precision weights plus the threshold and temperature."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        k: (v.half() if v.is_floating_point() else v).contiguous().clone()
        for k, v in model.state_dict().items()
    }
    save_file(state, directory / "resnet18_cxr.safetensors")
    (directory / "resnet18_cxr.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_model(directory=DEFAULT_DIR):
    """Return (model in eval mode, metadata dict)."""
    directory = Path(directory)
    model = build_model()
    state = load_file(directory / "resnet18_cxr.safetensors")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    meta = json.loads((directory / "resnet18_cxr.json").read_text())
    return model.eval(), meta


@torch.no_grad()
def predict_logits(model, x, batch_size=64):
    model.eval()
    return torch.cat([model(x[i : i + batch_size]).squeeze(1) for i in range(0, len(x), batch_size)])
