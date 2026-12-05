"""Run the Factorio RAG chain and score answers and retrieval on a gold set."""

import argparse
import json
import os
from datetime import datetime
from importlib.metadata import version
from math import isfinite
from pathlib import Path

from src.config import load_settings
from src.rag.service import answer

ROOT = Path(__file__).resolve().parent
METRIC_NAMES = ("faithfulness", "answer_relevancy")


def retrieval_scores(chunks, gold_ids, k):
    """Score ranked chunk IDs against the annotated gold IDs."""
    gold = set(gold_ids)
    if not gold or k < 1:
        raise ValueError("Retrieval scoring requires gold chunk IDs and a positive K")
    seen = set()
    first_rank = None
    for rank, chunk in enumerate(chunks[:k], start=1):
        chunk_id = chunk["chunk_id"]
        if chunk_id in gold:
            seen.add(chunk_id)
            if first_rank is None:
                first_rank = rank
    return {
        "first_relevant_rank": first_rank,
        "gold_count": len(gold),
        "relevant_found": len(seen),
        "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
        "recall_at_k": len(seen) / len(gold),
        "precision_at_k": len(seen) / k,
    }


def read_cases(path):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            columns = {
                "ID": "id",
                "Question": "question",
                "Reference answer": "reference",
                "Wiki source": "source",
                "Gold chunk IDs (JSON)": "gold_chunk_ids",
                "Previous questions (JSON)": "history_questions",
                "Standalone question": "standalone_question",
            }
            rows = book["Gold set"].values
            for row in rows:
                if columns.keys() <= set(row):
                    indexes = {field: row.index(header) for header, field in columns.items()}
                    break
            else:
                raise ValueError("The Gold set sheet is missing the evaluation headers")

            cases = []
            for row in rows:
                case = {field: row[i] for field, i in indexes.items()}
                if case["id"] is None:
                    continue
                case["gold_chunk_ids"] = json.loads(case["gold_chunk_ids"])
                case["history_questions"] = json.loads(case["history_questions"] or "[]")
                if not case["standalone_question"]:
                    del case["standalone_question"]
                cases.append(case)
        finally:
            book.close()
    else:
        cases = json.loads(path.read_text(encoding="utf-8-sig"))

    if not cases or len({case['id'] for case in cases}) != len(cases):
        raise ValueError("The gold set must contain cases with unique IDs")
    for case in cases:
        if any(not isinstance(case.get(key), str) or not case[key].strip()
               for key in ("id", "question", "reference", "source")):
            raise ValueError("Each case needs an ID, question, reference and source")
        if not case.get("gold_chunk_ids"):
            raise ValueError(f"{case['id']} needs at least one gold chunk ID")
        if case.get("history_questions") and not case.get("standalone_question"):
            raise ValueError(f"{case['id']} needs a standalone question for its follow-up")
    return cases


def collect(cases, retriever, llm, settings):
    rows = []
    for case in cases:
        history = []
        for question in case.get("history_questions", []):
            result = answer(question, history, retriever, llm, settings)
            if result["status"] != "ok":
                raise RuntimeError(f"{case['id']} (history): {result['error']['code']}")
            history.append(dict(question=question, answer=result["answer"], sources=result["sources"]))
        result = answer(case["question"], history, retriever, llm, settings)
        if result["status"] != "ok":
            raise RuntimeError(f"{case['id']}: {result['error']['code']}")
        chunks = result["retrieved_chunks"]
        rows.append(dict(case=case, history=history, search_query=result["search_query"],
                         user_input=case.get("standalone_question", case["question"]),
                         response=result["answer"], reference=case["reference"],
                         retrieved_contexts=[chunk["text"] for chunk in chunks], chunks=chunks,
                         retrieval=retrieval_scores(chunks, case["gold_chunk_ids"], settings["TOP_K"])))
        print(f"Collected {case['id']}: {len(chunks)} chunks", flush=True)
    return rows


def score(rows, settings, judge_model, embedding_model):
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, Faithfulness

    class QuestionEmbeddings(Embeddings):
        def embed_documents(self, texts):
            # Both inputs to Answer Relevancy are questions.
            return [vector.tolist() for vector in embedding_model.embed([f"query: {text}" for text in texts])]

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    judge = LangchainLLMWrapper(ChatOpenAI(api_key=settings["MISTRAL_API_KEY"],
                                          model=judge_model, base_url=settings["MISTRAL_BASE_URL"],
                                          temperature=0, timeout=settings["LLM_TIMEOUT_SECONDS"], max_retries=1))
    samples = [{key: row[key] for key in ("user_input", "response", "retrieved_contexts")}
               for row in rows]
    result = evaluate(EvaluationDataset.from_list(samples), llm=judge, embeddings=QuestionEmbeddings(),
                      metrics=[Faithfulness(), AnswerRelevancy()],
                      run_config=RunConfig(max_workers=2, max_retries=2), raise_exceptions=True)
    for row, scores in zip(rows, result.scores, strict=True):
        row["ragas"] = {name: float(scores[name]) for name in METRIC_NAMES}
        if not all(isfinite(value) for value in row["ragas"].values()):
            raise RuntimeError(f"{row['case']['id']}: Ragas did not return both scores")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--dataset", type=Path, help="Gold set JSON or Excel workbook with a Gold set sheet")
    input_group.add_argument("--from-capture", type=Path, help="Score a previous run without querying RAG again")
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    parser.add_argument("--judge-model", help="Model ID on the configured API; defaults to the RAG model")
    args = parser.parse_args()
    settings = load_settings()
    key, model, url = (settings[name] for name in ("MISTRAL_API_KEY", "MISTRAL_MODEL", "MISTRAL_BASE_URL"))
    if not key or key.lower() == "mock" or not model or not url:
        parser.error("Set real MISTRAL_API_KEY, MISTRAL_MODEL and MISTRAL_BASE_URL explicitly.")
    judge_model = args.judge_model or model

    if args.from_capture:
        run = json.loads(args.from_capture.read_text(encoding="utf-8"))
        if run["embedding_model"] != settings["EMBEDDING_MODEL"]:
            parser.error("The configured embedding model does not match the capture.")
        from fastembed import TextEmbedding

        embedding_model = TextEmbedding(model_name=settings["EMBEDDING_MODEL"],
                                        cache_dir=os.getenv("FASTEMBED_CACHE_PATH"), threads=4)
    else:
        from src.database.retriever import create_retriever
        from src.rag.generation import create_llm

        cases = read_cases(args.dataset or ROOT / "cases.json")
        llm = create_llm(settings)
        retriever = create_retriever(settings)
        try:
            gold_ids = {chunk_id for case in cases for chunk_id in case["gold_chunk_ids"]}
            points = retriever.client.retrieve(retriever.collection, ids=sorted(gold_ids), with_payload=False)
            if gold_ids != {str(point.id) for point in points}:
                parser.error("Some gold chunk IDs are missing from the index. Use the annotated index version.")
            run = dict(created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                       generation_model=model, embedding_model=settings["EMBEDDING_MODEL"],
                       top_k=settings["TOP_K"], index_points=retriever.client.count(retriever.collection, exact=True).count,
                       rows=collect(cases, retriever, llm, settings))
            embedding_model = retriever.model
        finally:
            retriever.close()
        save_json(args.output.with_suffix(".capture.json"), run)

    score(run["rows"], settings, judge_model, embedding_model)
    run.update(judge_model=judge_model, ragas_version=version("ragas"))
    save_json(args.output, run)
    print(f"Scored {len(run['rows'])} questions. Saved {args.output}")


if __name__ == "__main__":
    main()
