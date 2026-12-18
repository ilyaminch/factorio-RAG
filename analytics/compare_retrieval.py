"""Compare retrieval variants without calling the generation model."""

import argparse
from pathlib import Path
from statistics import mean

from analytics.evaluate import ROOT, read_cases, retrieval_scores, save_json
from src.config import load_settings
from src.database.retriever import create_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "cases.json")
    parser.add_argument("--output", type=Path, default=Path("data/retrieval-comparison.json"))
    args = parser.parse_args()
    cases = read_cases(args.dataset)
    settings = load_settings()
    retriever = create_retriever(settings)
    rows = []
    try:
        gold_ids = {chunk_id for case in cases for chunk_id in case["gold_chunk_ids"]}
        points = retriever.client.retrieve(retriever.collection, ids=sorted(gold_ids), with_payload=False)
        if gold_ids != {str(point.id) for point in points}:
            parser.error("Some annotated chunks are missing. Use the matching Qdrant index.")
        corpus_size = retriever.client.count(retriever.collection, exact=True).count
        for case in cases:
            # Use the annotated query to isolate retrieval from LLM rewriting.
            query = case.get("standalone_question", case["question"])
            dense = retriever.search(query, limit=8, rerank=False)
            baseline = retriever.search(query, limit=4, item_hints=False)
            reranked = retriever.search(query, limit=4)
            rows.append(dict(case=case, evaluated_query=query,
                             dense=dense, baseline=baseline, reranked=reranked,
                             dense_at_4=retrieval_scores(dense, case["gold_chunk_ids"], 4),
                             dense_at_8=retrieval_scores(dense, case["gold_chunk_ids"], 8),
                             baseline_at_4=retrieval_scores(baseline, case["gold_chunk_ids"], 4),
                             reranked_at_4=retrieval_scores(reranked, case["gold_chunk_ids"], 4)))
    finally:
        retriever.close()
    metrics = ("recall_at_k", "precision_at_k", "reciprocal_rank")
    methods = ("dense_at_4", "dense_at_8", "baseline_at_4", "reranked_at_4")
    averages = {method: {metric: mean(row[method][metric] for row in rows) for metric in metrics}
                for method in methods}
    save_json(args.output, dict(embedding_model=settings["EMBEDDING_MODEL"],
                                index_points=corpus_size, averages=averages, rows=rows))
    for method, scores in averages.items():
        print(method, {name: round(value, 4) for name, value in scores.items()})


if __name__ == "__main__":
    main()
