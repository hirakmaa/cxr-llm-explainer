"""Measure how often each LLM's reports agree with the evidence.

Three settings per LLM, on the same balanced sample of test images:
  plain          the LLM gets only the label and probability, and no rules
  grounded       the LLM gets the evidence and the rules, one attempt
  grounded+check rejected drafts go back to the LLM, up to two times
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cxr_llm.data import load_split
from cxr_llm.evidence import analyse
from cxr_llm.model import load_model
from cxr_llm.report import Explainer, plain_chat
from cxr_llm.verify import check_report

CHECKS = ("numbers", "conclusion", "zones", "unsupported", "treatment", "confidence", "comparison", "overclaim", "caution")
# The plain prompt does not ask for zones or a caution, so only these compare the settings fairly.
SHARED = ("numbers", "conclusion", "unsupported", "treatment", "confidence", "comparison", "overclaim")


def summarise(problem_list):
    n = len(problem_list)
    counts = collections.Counter(name for problems in problem_list for name in problems)
    return {
        "all_checks_passed": sum(not p for p in problem_list) / n,
        "shared_checks_passed": sum(not set(p) & set(SHARED) for p in problem_list) / n,
        "failure_rate": {name: counts[name] / n for name in CHECKS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--images", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    images, labels = load_split("test")
    rng = np.random.default_rng(args.seed)
    index = np.concatenate([rng.choice(np.flatnonzero(labels == c), args.images // 2, replace=False) for c in (0, 1)])
    model, meta = load_model()
    evidence, _ = analyse(model, meta, images[index])
    explainer = Explainer(args.llm)

    rows, start = [], time.time()
    for i in range(0, len(evidence), args.batch_size):
        batch = evidence[i : i + args.batch_size]
        plain = explainer.generate([plain_chat(e) for e in batch])
        for j, (e, text, report) in enumerate(zip(batch, plain, explainer.explain(batch))):
            rows.append({
                "test_index": int(index[i + j]),
                "true_label": int(labels[index[i + j]]),
                "evidence": vars(e),
                "plain": {"text": text, "problems": check_report(text, e)},
                "grounded_first_problems": report.problems[0] if report.problems else {},
                "report": {"text": report.text, "source": report.source, "attempts": report.attempts},
            })
        print(f"{len(rows)}/{len(evidence)} images, {time.time() - start:.0f}s", flush=True)

    n = len(rows)
    result = {
        "llm": args.llm,
        "images": n,
        "seed": args.seed,
        "plain": summarise([r["plain"]["problems"] for r in rows]),
        "grounded": summarise([r["grounded_first_problems"] for r in rows]),
        "grounded+check": {
            "llm_passed_by_attempt": [
                sum(r["report"]["source"] == "llm" and r["report"]["attempts"] <= a for r in rows) / n for a in (1, 2, 3)
            ],
            "template_used": sum(r["report"]["source"] == "template" for r in rows) / n,
        },
    }
    name = args.llm.split("/")[-1].lower()
    out = ROOT / "results"
    (out / f"reports_{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    with open(out / f"reports_{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
