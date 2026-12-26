"""Gradio demo: upload an X-ray, see the heatmap and the verified report."""
import functools

import gradio as gr
import matplotlib
import numpy as np

from cxr_llm.data import to_gray
from cxr_llm.evidence import analyse
from cxr_llm.model import load_model
from cxr_llm.report import Explainer

model, meta = load_model()
explainer = functools.lru_cache(maxsize=1)(Explainer)  # loads the LLM on first use


def overlay(gray, cam):
    color = matplotlib.colormaps["inferno"](cam)[..., :3]
    alpha = 0.55 * cam[..., None]
    return ((gray[..., None] / 255 * (1 - alpha) + color * alpha) * 255).astype(np.uint8)


def explain(image):
    if image is None:
        raise gr.Error("Upload a chest X-ray first.")
    gray = to_gray(image)
    evidence, cams = analyse(model, meta, gray[None])
    report = explainer().explain(evidence)[0]
    source = "Written by the LLM and passed every check" if report.source == "llm" else "Fixed template, because the LLM drafts failed the checks"
    return overlay(gray, cams[0]), report.text, evidence[0].as_prompt(), source


demo = gr.Interface(
    fn=explain,
    inputs=gr.Image(type="pil", label="Chest X-ray"),
    outputs=[
        gr.Image(label="Where the classifier looked"),
        gr.Textbox(label="Report", lines=6),
        gr.Textbox(label="Evidence given to the LLM", lines=5),
        gr.Textbox(label="Report source"),
    ],
    examples=[["examples/pneumonia.png"], ["examples/normal.png"]],
    cache_examples=False,
    flagging_mode="never",
    title="Chest X-ray explainer",
    description="Research demo, not a medical device. Trained on X-rays of children aged one to five.",
)

if __name__ == "__main__":
    demo.launch()
