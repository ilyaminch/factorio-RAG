"""Re-score the original Factual Correctness zeroes without generating answers."""

import argparse
import json
from pathlib import Path

from analytics.evaluate import save_json, score
from src.config import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-model", required=True)
    args = parser.parse_args()
    original = json.loads(args.source.read_text(encoding="utf-8"))
    if args.judge_model == original["judge_model"]:
        parser.error("Choose a different judge.")
    if not all("factual_correctness" in row.get("ragas", {}) for row in original["rows"]):
        parser.error("The original run must have all Factual Correctness scores.")

    selected = []
    for row in original["rows"]:
        if row["ragas"]["factual_correctness"] == 0:
            selected.append({key: value for key, value in row.items() if key != "ragas"})
    if not selected:
        parser.error("The source run has no zero scores to review.")
    run = {**original, "rows": selected, "case_count": len(selected),
           "original_judge_model": original["judge_model"]}
    score(run, load_settings(), args.judge_model, None,
          args.output.with_suffix(".scoring.json"), workers=6, requests_per_minute=15,
          metric_names=("factual_correctness",))
    save_json(args.output, run)


if __name__ == "__main__":
    main()
