"""Re-score frozen retrieval results against the same audited gold labels."""

import argparse
import json
from pathlib import Path
from statistics import mean

from analytics.evaluate import ROOT, retrieval_scores, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/item-hints-original.json"))
    parser.add_argument("--holdout", type=Path, default=Path("data/item-hints-holdout.json"))
    parser.add_argument("--live", type=Path, default=Path("data/ragas-item-hints.json"))
    parser.add_argument("--audit", type=Path, default=ROOT / "relevance-audit.json")
    parser.add_argument("--output", type=Path, default=Path("data/relevance-rescored.json"))
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    live = {row["case"]["id"]: row for row in json.loads(args.live.read_text(encoding="utf-8"))["rows"]}
    cohorts = {}
    seen = set()
    for label, path in (("original", args.original), ("holdout", args.holdout)):
        cohort = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for row in cohort["rows"]:
            case = row["case"]
            case_id = case["id"]
            seen.add(case_id)
            label_audit = audit["cases"][case_id]
            old_gold = set(case["gold_chunk_ids"])
            retrieved = {"before": row["baseline"], "after": row["reranked"]}
            if label == "original":
                retrieved["live"] = live[case_id]["chunks"]
            if any(len(hits) != 4 for hits in retrieved.values()):
                raise ValueError(f"{case_id}: expected four ranked chunks per search")
            pool = {hit["chunk_id"] for hits in retrieved.values() for hit in hits}
            added = {entry["chunk_id"] for entry in label_audit["added_gold"]}
            if pool != set(label_audit["pool_chunk_ids"]) or not added <= pool or added & old_gold:
                raise ValueError(f"{case_id}: audited labels do not match the ranked inputs")
            new_gold = old_gold | added
            scores = {name: {
                "original_labels": retrieval_scores(hits, old_gold, 4),
                "audited_labels": retrieval_scores(hits, new_gold, 4),
            } for name, hits in retrieved.items()}
            rows.append(dict(case=case, added_gold=label_audit["added_gold"], scores=scores,
                             ranks={name: [hit["chunk_id"] for hit in hits] for name, hits in retrieved.items()}))
        averages = {name: {labels: {metric: mean(r["scores"][name][labels][metric] for r in rows)
                     for metric in ("precision_at_k", "recall_at_k", "reciprocal_rank")}
                     for labels in ("original_labels", "audited_labels")} for name in rows[0]["scores"]}
        cohorts[label] = dict(rows=rows, averages=averages)
        print(label, averages)
    if seen != set(audit["cases"]):
        raise ValueError("Audit and evaluation cases differ")
    save_json(args.output, dict(policy=audit["policy"], cohorts=cohorts))


if __name__ == "__main__":
    main()
