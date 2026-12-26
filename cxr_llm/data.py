"""PneumoniaMNIST at 224x224, read from a pinned Hugging Face revision."""
import io

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "danjacobellis/pneumoniamnist_224"
REVISION = "8892589e2a32f32e13c3eb39de23e565ebd9db91"
SPLITS = ("train", "validation", "test")
SIZE = 224
# The backbone was pretrained on ImageNet, so inputs use ImageNet statistics.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_split(split):
    """Return (images, labels): uint8 [N, 224, 224] grayscale and int64 [N]."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = hf_hub_download(
        REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    table = pq.read_table(path, columns=["image", "label"]).to_pylist()
    images = np.stack([to_gray(Image.open(io.BytesIO(row["image"]["bytes"]))) for row in table])
    labels = np.array([row["label"][0] for row in table], dtype=np.int64)
    return images, labels


def to_gray(image):
    """Resize any PIL image to the uint8 grayscale array the model expects."""
    image = image.convert("L")
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


def to_input(images):
    """uint8 [N, H, W] array to a normalised float tensor [N, 3, H, W]."""
    x = torch.from_numpy(np.array(images, copy=True)).float().div_(255)
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std
