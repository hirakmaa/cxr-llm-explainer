"""Rule-based checks that compare a generated report with the evidence.

The rules read words, not meaning. They catch the common failures of small models
(wrong numbers, flipped conclusions, invented findings), but passing them does not
prove that a report is correct.
"""
import re

from .evidence import PNEUMONIA

# Things the classifier never measured, so no report may mention them.
UNSUPPORTED = (
    "effusion", "consolidation", "opacity", "opacities", "infiltrate", "infiltrates", "nodule",
    "nodules", "mass", "tumor", "tumour", "cancer", "fracture", "cardiomegaly", "pneumothorax",
    "edema", "oedema", "atelectasis", "tuberculosis", "covid", "covid-19", "bacterial", "viral",
    "infection", "infections", "lung involvement", "fever", "cough", "inflammation", "fluid", "lesion", "lesions", "scarring", "abscess",
)
TREATMENT = (
    "antibiotic", "antibiotics", "prescribe", "prescribed", "medication", "medications", "dose",
    "dosage", "amoxicillin", "azithromycin", "steroid", "steroids", "oxygen therapy",
)
_NEGATED = re.compile(
    r"\b(?:no|not|without|absence of|rather than|unlikely|negative for|rules? out|ruled out)\b"
    r"[^.;]{0,60}\bpneumonia\b"
    r"|\bpneumonia\b[^.;]{0,20}\b(?:is|was)\s+(?:not|unlikely|absent)\b"
)
_ZONE = re.compile(r"\b(upper|middle|mid|lower)[\s-]+(left|right)\b|\b(left|right)[\s-]+(upper|middle|mid|lower)\b")
# "This tool is used by radiologists" is not a caution, so the sentence must also ask for review.
_EXPERT = re.compile(r"\b(?:radiologist|clinician|doctor|physician|professional)s?\b")
_DUTY = re.compile(r"\b(?:must|should|needs?|necessary|required|important)\b")
_REVIEW = re.compile(r"\b(?:review|confirm|interpret|consult|check|assess|evaluat|verif|examin)")
_OVERCLAIM = re.compile(
    r"\b(?:no doubt|without (?:a )?doubt|certainty|certainly|definitive(?:ly)?|guarantees?|proves?|proven"
    r"|confidently conclude|highly reliable|highly accurate|diagnose[sd]? (?:the patient|accurately)"
    r"|(?:areas?|zones?|regions?) (?:are|is) (?:likely )?affected|used by (?:radiologist|doctor|clinician)s?)\b"
)
_BAND = re.compile(
    r"\b(high|moderate|low)(?:ly)?(?:[\s-]+(?:level|degree)(?:\s+of)?)?[\s-]+confiden(?:ce|t)\b"
    r"|\bconfidence(?:\s+level)?\s+(?:is|was|of)\s+(?:also\s+)?(?:very\s+|extremely\s+)?(high|moderate|low)\b"
)
_SIDE = re.compile(r"\b(below|under|lower than|less than|above|over|exceed(?:s|ing)?|higher than|greater than)\b[^.;%]{0,50}\bthreshold\b")


def _contains(text, words):
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b", text)]


def says_pneumonia(text):
    """True or False for the conclusion of the text, or None when it states none."""
    text = text.lower()
    if _NEGATED.search(text):
        return False
    # "pneumonia probability 3%" reports a number, not a conclusion.
    remainder = re.sub(r"\bpneumonia\s+(?:probability|threshold|score)|(?:probability|likelihood|chance|risk)\s+of\s+(?:having\s+)?pneumonia", " ", text)
    if re.search(r"\bnormal\b", remainder) and not re.search(r"\b(?:not|ab)[\s-]*normal\b", remainder):
        return False
    if re.search(r"\bpneumonia\b", remainder):
        return True
    return None


def check_report(text, evidence):
    """Return a dict of check name to problem description. Empty means every check passed."""
    problems = {}
    lower = text.lower()

    allowed = {evidence.probability, 100 - evidence.probability, evidence.threshold}
    shares = [share for _, share in evidence.zones]
    allowed |= {*shares, sum(shares)}  # "together 67%" is correct arithmetic
    numbers = [float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", lower)]
    wrong = sorted({n for n in numbers if n not in allowed})
    if wrong:
        problems["numbers"] = "percentages not in the evidence: " + ", ".join(f"{n:g}%" for n in wrong)
    elif evidence.probability not in numbers:
        problems["numbers"] = f"the pneumonia probability ({evidence.probability}%) is missing"

    # The conclusion must come first, so later cautions cannot change how it is read.
    first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    expected = evidence.label == PNEUMONIA
    if says_pneumonia(first) is not expected:
        problems["conclusion"] = f"the first sentence must state the result: {evidence.label}"

    named = set()
    for a, b, c, d in _ZONE.findall(lower):
        row, column = (a, b) if a else (d, c)
        named.add(f"{'middle' if row == 'mid' else row} {column}")
    known = {name for name, _ in evidence.zones}
    if named - known:
        problems["zones"] = "zones not in the evidence: " + ", ".join(sorted(named - known))
    elif known and not named:
        problems["zones"] = "no image zone is named"

    found = _contains(lower, UNSUPPORTED)
    if found:
        problems["unsupported"] = "findings the classifier did not measure: " + ", ".join(found)
    found = _contains(lower, TREATMENT)
    if found:
        problems["treatment"] = "treatment advice: " + ", ".join(found)
    bands = {a or b for a, b in _BAND.findall(lower)}
    if bands - {evidence.confidence}:
        problems["confidence"] = f"the confidence level must be {evidence.confidence}"
    # "31%, which falls below the threshold of 24%" uses correct numbers but compares them wrongly.
    side = _SIDE.search(lower)
    if side and (side[1] in ("below", "under", "lower than", "less than")) is expected:
        problems["comparison"] = "the probability is on the other side of the decision threshold"
    found = sorted(set(_OVERCLAIM.findall(lower)))
    if found:
        problems["overclaim"] = "claims the evidence does not support: " + ", ".join(found)
    sentences = re.split(r"(?<=[.!?;])\s+", lower)
    if not any(_EXPERT.search(s) and _DUTY.search(s) and _REVIEW.search(s) for s in sentences):
        problems["caution"] = "does not say that a radiologist must review the image"
    return problems
