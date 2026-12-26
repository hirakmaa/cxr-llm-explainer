"""Explain one X-ray: python -m cxr_llm.cli image.png"""
import argparse

from PIL import Image

from .data import to_gray
from .evidence import analyse
from .model import load_model
from .report import DEFAULT_LLM, Explainer, template_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--llm", default=DEFAULT_LLM)
    parser.add_argument("--no-llm", action="store_true", help="use the fixed template instead of an LLM")
    args = parser.parse_args()

    model, meta = load_model()
    evidence = analyse(model, meta, to_gray(Image.open(args.image))[None])[0][0]
    print("Evidence\n" + evidence.as_prompt() + "\n")
    if args.no_llm:
        print("Report (template)\n" + template_report(evidence))
        return
    report = Explainer(args.llm).explain([evidence])[0]
    print(f"Report ({report.source}, attempt {report.attempts})\n{report.text}")


if __name__ == "__main__":
    main()
