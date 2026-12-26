import numpy as np
import pytest
import torch
from PIL import Image

from cxr_llm import report as report_module
from cxr_llm.data import to_gray, to_input
from cxr_llm.evidence import Evidence, analyse
from cxr_llm.gradcam import ZONES, grad_cam, zone_shares
from cxr_llm.model import build_model, load_model, save_model
from cxr_llm.report import Explainer, template_report

EVIDENCE = Evidence("pneumonia", 93, 61, "high", (("lower right", 41), ("middle right", 27)))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model().eval()


class ScriptedExplainer(Explainer):
    """Returns prepared drafts, so the retry logic is tested without an LLM."""

    def __init__(self, drafts):
        self.drafts, self.chats = list(drafts), []

    def generate(self, conversations, max_new_tokens=200):
        self.chats.append(conversations)
        return [self.drafts.pop(0) for _ in conversations]


def test_any_image_size_and_mode_is_accepted():
    array = to_gray(Image.new("RGBA", (300, 500), "white"))
    assert array.shape == (224, 224) and array.dtype == np.uint8
    assert to_input(array[None]).shape == (1, 3, 224, 224)


def test_grad_cam_shape_and_range(model):
    x = torch.randn(3, 3, 224, 224)
    cam = grad_cam(model, x, torch.tensor([True, False, True]))
    assert cam.shape == (3, 224, 224)
    assert cam.min() >= 0 and cam.max() <= 1


def test_zone_shares_find_the_right_zone():
    cam = torch.zeros(224, 224)
    cam[180:200, 150:170] = 1
    shares = zone_shares(cam)
    assert set(shares) == set(ZONES)
    assert shares["lower right"] == pytest.approx(1)
    assert sum(zone_shares(torch.rand(224, 224)).values()) == pytest.approx(1, abs=1e-4)
    assert sum(zone_shares(torch.zeros(224, 224)).values()) == 0


def test_saved_model_gives_the_same_prediction(model, tmp_path):
    save_model(model, {"threshold": 0.5, "temperature": 1.0}, tmp_path)
    loaded, meta = load_model(tmp_path)
    images = np.random.default_rng(0).integers(0, 255, (2, 224, 224), dtype=np.uint8)
    with torch.no_grad():
        assert torch.allclose(model(to_input(images)), loaded(to_input(images)), atol=0.05)
    evidence, cams = analyse(loaded, meta, images)
    assert len(evidence) == 2 and cams.shape == (2, 224, 224)


def test_good_draft_is_kept():
    result = ScriptedExplainer([template_report(EVIDENCE)]).explain([EVIDENCE])[0]
    assert (result.source, result.attempts, result.problems) == ("llm", 1, [])


def test_bad_draft_is_sent_back_with_its_problems():
    bad = template_report(EVIDENCE).replace("93%", "12%")
    explainer = ScriptedExplainer([bad, template_report(EVIDENCE)])
    result = explainer.explain([EVIDENCE])[0]
    assert (result.source, result.attempts) == ("llm", 2)
    assert "12%" in explainer.chats[1][0][-1]["content"]


def test_template_is_used_when_every_draft_fails():
    result = ScriptedExplainer(["bad"] * 3).explain([EVIDENCE], retries=2)[0]
    assert result.source == "template"
    assert report_module.check_report(result.text, EVIDENCE) == {}
