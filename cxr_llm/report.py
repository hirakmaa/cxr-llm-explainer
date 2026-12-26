"""Turn evidence into a short report with a local instruction-tuned LLM."""
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .evidence import PNEUMONIA
from .verify import check_report

DEFAULT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
# Pinned so that the reported results can be reproduced.
REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

SYSTEM = (
    "You explain the output of a chest X-ray classifier to a non-specialist. You cannot see the "
    "image. Use only the evidence you are given. Never add medical findings, symptoms, causes or "
    "treatment."
)
GROUNDED = """Evidence:
{evidence}

Write one paragraph of 3 or 4 plain sentences.
1. First sentence: say that the classifier's result is "{label}".
2. Give the pneumonia probability and the confidence level.
3. Name the image zones the classifier relied on, exactly as written above.
4. End with exactly this sentence: This is a research tool, and a radiologist must review the image.
Copy every number exactly. Do not claim certainty. Do not use lists or headings."""
# The baseline for the ablation: the LLM gets the prediction, but no evidence or rules.
PLAIN = """A chest X-ray classifier gave this result: {label} (pneumonia probability {probability}%).
Write a short report of 3 or 4 sentences that explains this result to a non-specialist."""


@dataclass
class Report:
    text: str
    source: str  # "llm" or "template"
    attempts: int
    problems: list = field(default_factory=list)  # problems found in each rejected attempt


def template_report(evidence):
    """A fixed-wording report, used when the LLM never passes the checks."""
    if evidence.label == PNEUMONIA:
        first = "The classifier's result for this image is pneumonia."
    else:
        first = "The classifier's result for this image is normal."
    zones = " and ".join(f"the {name} zone ({share}%)" for name, share in evidence.zones)
    where = f" It relied most on {zones} of the image." if zones else ""
    return (
        f"{first} The estimated pneumonia probability is {evidence.probability}%, against a "
        f"decision threshold of {evidence.threshold}%, and the confidence is {evidence.confidence}."
        f"{where} This is a research tool, and a radiologist must review the image."
    )


class Explainer:
    def __init__(self, name=DEFAULT_LLM, dtype="auto"):
        revision = REVISIONS.get(name)
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        self.model.to(device).eval()

    @torch.no_grad()
    def generate(self, conversations, max_new_tokens=200):
        """Greedy generation for a batch of chat conversations."""
        prompts = [
            self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        output = self.model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
        new = output[:, batch["input_ids"].shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(new, skip_special_tokens=True)]

    def explain(self, evidence_list, retries=2):
        """One verified report per evidence item.

        A rejected draft goes back to the LLM with the list of problems. After `retries`
        failed corrections the template is used, so no unverified text is returned.
        """
        chats = [grounded_chat(e) for e in evidence_list]
        reports = [None] * len(evidence_list)
        rejected = [[] for _ in evidence_list]
        pending = list(range(len(evidence_list)))
        for attempt in range(1, retries + 2):
            if not pending:
                break
            drafts = self.generate([chats[i] for i in pending])
            still = []
            for i, draft in zip(pending, drafts):
                problems = check_report(draft, evidence_list[i])
                if not problems:
                    reports[i] = Report(draft, "llm", attempt, rejected[i])
                    continue
                rejected[i].append(problems)
                chats[i] = grounded_chat(evidence_list[i]) + correction(draft, problems)
                still.append(i)
            pending = still
        for i in pending:
            reports[i] = Report(template_report(evidence_list[i]), "template", retries + 1, rejected[i])
        return reports


def grounded_chat(evidence):
    user = GROUNDED.format(evidence=evidence.as_prompt(), label=evidence.label)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def plain_chat(evidence):
    user = PLAIN.format(label=evidence.label, probability=evidence.probability)
    return [{"role": "user", "content": user}]


def correction(draft, problems):
    issues = "\n".join(f"- {p}" for p in problems.values())
    return [
        {"role": "assistant", "content": draft},
        {"role": "user", "content": f"Your report has these problems:\n{issues}\nWrite the corrected report only."},
    ]
