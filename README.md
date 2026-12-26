# Chest X-ray explainer: a CNN, a local LLM and a checker

A deep learning model reads a chest X-ray and decides between *normal* and *pneumonia*. A large
language model then explains that decision in plain English. A rule-based checker compares the
explanation with the model's real output, and sends it back or replaces it when they disagree.

Everything runs locally on a CPU. No API key is needed.

> **Research and teaching only.** This is not a medical device and must not be used for diagnosis.

![X-rays and heatmaps for one image of each outcome](figures/heatmaps.png)

## How it works

```mermaid
flowchart LR
    A[X-ray] --> B[ResNet-18<br>calibrated probability]
    B --> C[Grad-CAM<br>heatmap by zone]
    B --> D[Evidence]
    C --> D
    D --> E[Qwen2.5 LLM<br>writes a report]
    E --> F{Checker}
    F -- passes --> G[Report]
    F -- problems, up to 2 times --> E
    F -- still failing --> H[Fixed template]
```

1. **Classifier.** A ResNet-18 pretrained on ImageNet, fine-tuned on PneumoniaMNIST at 224×224.
   Temperature scaling and the decision threshold are fitted on the validation split.
2. **Evidence.** The label, probability, threshold, confidence band, and the two image zones that
   hold the most Grad-CAM heat. The LLM never sees the image, only these facts.
3. **LLM.** Qwen2.5-1.5B-Instruct writes three or four sentences from the evidence.
4. **Checker.** Rules look for wrong percentages, a wrong conclusion, a wrong zone, a wrong
   confidence level, a wrong comparison with the threshold, findings the classifier never measured,
   treatment advice, overclaiming, and a missing "a radiologist must review" sentence.

Example output for `examples/normal.png`:

> The chest X-ray classifier determined the image to be normal. The likelihood of pneumonia in the
> image is 1%, which falls below the decision threshold of 24%. The classifier has a high confidence
> level. It primarily relied on two zones for its assessment: the middle left zone, contributing 32%
> to the heatmap, and the lower left zone, contributing 29% to the heatmap. This is a research tool;
> a radiologist must review the image to confirm any potential abnormalities.

## Results

All numbers come from the scripts in this repository and are stored in [`results/`](results).

### Classifier, 624 test images

| Metric | Value | 95% interval |
|---|---|---|
| AUC | 0.992 | 0.985 to 0.997 |
| Accuracy | 95.7% | 94.1% to 97.1% |
| Sensitivity | 99.5% | 98.7% to 100% |
| Specificity | 89.3% | 85.5% to 93.2% |

The model missed 2 of 390 pneumonia images and raised 25 false alarms on 234 normal images. This is
one training run with one seed. The intervals cover the choice of test images, not the variation
between training runs. For reference, the [MedMNIST v2 paper](https://arxiv.org/abs/2110.14795)
reports AUC 0.956 and accuracy 86.4% for its ResNet-18 at 224×224, with a different training setup.

<img src="figures/roc.png" width="420" alt="ROC curve on the test set">

**Do the heatmaps mean anything?** Blurring the hottest 20% of each image lowered the logit of the
predicted class by 3.11 on average. Blurring random areas of the same size lowered it by 1.53. The
heatmap area had the larger effect in 85% of the images.

### Reports, 100 test images (50 normal, 50 pneumonia)

| Reports that pass | Qwen2.5 0.5B | Qwen2.5 1.5B |
|---|---|---|
| All checks, 1 attempt | 32% | 71% |
| All checks, after 1 correction | 54% | 73% |
| All checks, after 2 corrections | 60% | 87% |
| Replaced by the template | 40% | 13% |

![Share of reports that pass every check](figures/report_checks.png)

Giving the LLM evidence and rules also helps by itself. The table below counts only the checks that
are fair to a plain prompt ("explain this result"), so it leaves out zones and the caution sentence.

| Fair checks passed, 1 attempt | Qwen2.5 0.5B | Qwen2.5 1.5B |
|---|---|---|
| Plain prompt | 41% | 45% |
| Evidence and rules | 72% | 73% |

## Quick start

The trained weights (22 MB) are included. The LLM (about 3 GB) downloads on first use.

```bash
git clone https://github.com/hirakmaa/cxr-llm-explainer.git
cd cxr-llm-explainer
pip install -r requirements.txt

python -m cxr_llm.cli examples/pneumonia.png            # one image, with the LLM
python -m cxr_llm.cli examples/pneumonia.png --no-llm   # template only, no LLM download
python app.py                                           # web demo at http://127.0.0.1:7860
```

Use `--llm Qwen/Qwen2.5-0.5B-Instruct` for a smaller, less accurate LLM.

## Reproduce the results

```bash
python scripts/train.py                  # about 6 minutes on a 4-core CPU with AMX
python scripts/evaluate_classifier.py
python scripts/evaluate_reports.py --llm Qwen/Qwen2.5-0.5B-Instruct
python scripts/evaluate_reports.py --llm Qwen/Qwen2.5-1.5B-Instruct
python scripts/make_figures.py
python -m pytest
```

The dataset and LLM revisions are pinned. Small differences between machines are still possible.

## Project layout

| Path | Contents |
|---|---|
| `cxr_llm/data.py`, `model.py` | dataset loading, ResNet-18, saved weights |
| `cxr_llm/gradcam.py`, `evidence.py` | heatmaps, zones, and the facts given to the LLM |
| `cxr_llm/report.py` | prompts, generation, correction loop, template |
| `cxr_llm/verify.py` | the checker |
| `scripts/` | training, evaluation, figures |
| `results/` | metrics, and every generated report with the problems found in it |

## Limitations

- **The checker reads words, not meaning.** Reports that pass can still be wrong. In the 1.5B
  reports that passed, a read-through found small errors such as "three zones" when there were two.
  In the 0.5B reports it found worse ones, such as a *normal* result described as an area "where lung
  tissue may be affected by pneumonia". The pass rates above are therefore upper bounds on
  correctness.
- **The checker was improved during evaluation.** Two earlier runs on other random samples of the
  test images showed that it rejected correct sums and missed wrong threshold comparisons. The rules
  were fixed, and the results above come from a new random sample that may share images with them.
- **A faithful report is not a correct diagnosis.** The report explains what the classifier said,
  including when the classifier is wrong.
- **Heatmaps are coarse.** Grad-CAM works on a 7×7 grid here, and it often covers the heart and spine
  as well as the lungs. "Left" and "right" are sides of the image, not of the patient.
- **Narrow data.** All images are of children aged one to five from one hospital in Guangzhou. The
  model has not been tested on adults or on other hospitals. Patient identifiers are not available
  in this version of the dataset, so patient overlap between splits could not be checked.

## Data, models and licences

- Code: MIT, see [LICENSE](LICENSE).
- Images: [PneumoniaMNIST](https://medmnist.com/) (CC BY 4.0), loaded from the
  [224×224 copy on Hugging Face](https://huggingface.co/datasets/danjacobellis/pneumoniamnist_224).
  The images in `examples/` and `figures/` come from its test split.
- LLMs: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
- Backbone: [timm/resnet18.a1_in1k](https://huggingface.co/timm/resnet18.a1_in1k) (Apache 2.0).

## References

1. J. Yang et al. "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image
   classification." *Scientific Data*, 2023.
2. D. S. Kermany et al. "Identifying medical diagnoses and treatable diseases by image-based deep
   learning." *Cell*, 2018.
3. R. R. Selvaraju et al. "Grad-CAM: Visual explanations from deep networks via gradient-based
   localization." *ICCV*, 2017.
4. C. Guo et al. "On calibration of modern neural networks." *ICML*, 2017.
