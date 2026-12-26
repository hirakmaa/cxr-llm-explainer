import pytest

from cxr_llm.evidence import Evidence, make_evidence
from cxr_llm.report import template_report
from cxr_llm.verify import check_report, says_pneumonia

SICK = Evidence("pneumonia", 93, 61, "high", (("lower right", 41), ("middle right", 27)))
WELL = Evidence("normal", 4, 61, "high", (("middle left", 35), ("upper left", 22)))
GOOD = (
    "The classifier's result is pneumonia. The probability is 93% with high confidence. "
    "It relied on the lower right zone (41%). A radiologist must review the image."
)


@pytest.mark.parametrize("evidence", [SICK, WELL])
def test_template_always_passes(evidence):
    assert check_report(template_report(evidence), evidence) == {}


def test_correct_report_passes():
    assert check_report(GOOD, SICK) == {}


def test_sum_of_zone_shares_is_allowed():
    text = GOOD.replace("zone (41%)", "zone and the middle right zone (together 68%)")
    assert check_report(text, SICK) == {}
    assert "numbers" in check_report(text.replace("68%", "67%"), SICK)


@pytest.mark.parametrize(
    "old, new, check",
    [
        ("93%", "97%", "numbers"),
        ("The probability is 93%", "The probability is high", "numbers"),
        ("result is pneumonia", "result is normal", "conclusion"),
        ("lower right", "upper left", "zones"),
        ("lower right", "right upper", "zones"),
        ("high confidence", "high confidence and shows consolidation", "unsupported"),
        ("A radiologist must", "Take antibiotics. A radiologist must", "treatment"),
        ("A radiologist must review the image.", "", "caution"),
        ("A radiologist must review the image.", "This tool is used by radiologists.", "caution"),
        ("A radiologist must", "There is no doubt. A radiologist must", "overclaim"),
        ("high confidence", "low confidence", "confidence"),
        ("high confidence", "a moderate degree of confidence", "confidence"),
        ("93% with", "93%, below the decision threshold of 61%, with", "comparison"),
    ],
)
def test_each_error_is_caught(old, new, check):
    assert old in GOOD
    assert check in check_report(GOOD.replace(old, new), SICK)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The result is pneumonia.", True),
        ("The result is normal.", False),
        ("There is no sign of pneumonia.", False),
        ("Pneumonia is unlikely.", False),
        ("The X-ray is normal, with a pneumonia probability of 4%.", False),
        ("The X-ray is abnormal and suggests pneumonia.", True),
        ("The probability of pneumonia is 93%.", None),
        ("The scan was processed.", None),
    ],
)
def test_conclusion_reading(text, expected):
    assert says_pneumonia(text) is expected


def test_threshold_decides_the_label():
    shares = {"upper left": 0.7, "lower right": 0.3}
    assert make_evidence(0.61, 0.60, shares).label == "pneumonia"
    assert make_evidence(0.59, 0.60, shares).label == "normal"
    assert make_evidence(0.59, 0.60, shares).zones == (("upper left", 70), ("lower right", 30))


def test_probability_is_never_shown_as_0_or_100():
    shares = {"upper left": 1.0}
    assert make_evidence(0.9999, 0.5, shares).probability == 99
    assert make_evidence(0.0001, 0.5, shares).probability == 1


def test_mass_is_not_matched_inside_other_words():
    assert "unsupported" not in check_report(GOOD + " Massive datasets are not used.", SICK)
