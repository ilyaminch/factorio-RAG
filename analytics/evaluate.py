"""Run the Factorio RAG chain and score answers and retrieval on a gold set."""

import argparse
import asyncio
import json
import os
from datetime import datetime
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

from src.config import load_settings
from src.rag.service import answer

ROOT = Path(__file__).resolve().parent
METRIC_NAMES = ("faithfulness", "answer_relevancy", "llm_context_precision_with_reference",
                "context_recall", "factual_correctness")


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


def _answer_case(question, history, retriever, llm, settings):
    for delay in (5, 15, None):
        result = answer(question, history, retriever, llm, settings)
        if result["status"] == "ok" or delay is None:
            return result
        error = result["error"]
        message = error.get("message", "").lower()
        transient = error["code"] == "LLM_TIMEOUT" or (
            error["code"] == "LLM_ERROR" and any(
                marker in message for marker in ("connection", "ошибка 5", "code: 5", "code: 429", "лимит")
            )
        )
        if not transient:
            return result
        sleep(delay)


def collect(cases, retriever, llm, settings, on_row=None):
    rows = []
    for case in cases:
        history = []
        for question in case.get("history_questions", []):
            result = _answer_case(question, history, retriever, llm, settings)
            if result["status"] != "ok":
                raise RuntimeError(f"{case['id']} (history): {result['error']['code']}")
            history.append(dict(question=question, answer=result["answer"], sources=result["sources"]))
        result = _answer_case(case["question"], history, retriever, llm, settings)
        if result["status"] != "ok":
            raise RuntimeError(f"{case['id']}: {result['error']['code']}")
        chunks = result["retrieved_chunks"]
        rows.append(dict(case=case, history=history, search_query=result["search_query"],
                         user_input=case.get("standalone_question", case["question"]),
                         response=result["answer"], reference=case["reference"],
                         retrieved_contexts=[chunk["text"] for chunk in chunks], chunks=chunks,
                         retrieval=retrieval_scores(chunks, case["gold_chunk_ids"], settings["TOP_K"])))
        print(f"Collected {case['id']}: {len(chunks)} chunks", flush=True)
        if on_row is not None:
            on_row(rows[-1])
    return rows


def score(run, settings, judge_model, embedding_model, progress_path, workers, requests_per_minute,
          metric_names=METRIC_NAMES, *, allow_partial=False):
    import httpx
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import RunConfig, SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy, Faithfulness, FactualCorrectness,
        LLMContextPrecisionWithReference, LLMContextRecall,
    )

    class QuestionEmbeddings(Embeddings):
        def embed_documents(self, texts):
            # Both inputs to Answer Relevancy are questions.
            return [vector.tolist() for vector in embedding_model.embed([f"query: {text}" for text in texts])]

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    local_schemas = {}

    class LocalChatOpenAI(ChatOpenAI):
        async def agenerate_prompt(self, prompts, stop=None, callbacks=None, **kwargs):
            if len(prompts) == 1:
                # Match the schema of this prompt, including when Ragas calls a repair prompt.
                signature = prompts[0].to_string().partition("as specified in JSON Schema:\n")[2]
                schema = local_schemas.get(signature.partition("\n")[0])
                if schema is not None:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {"name": schema["title"], "schema": schema},
                    }
            # LM Studio returns one choice per request.
            n = kwargs.pop("n", self.n) or 1
            generate = super().agenerate_prompt
            result = await generate(prompts, stop=stop, callbacks=callbacks, n=1, **kwargs)
            for _ in range(n - 1):
                extra = await generate(prompts, stop=stop, callbacks=callbacks, n=1, **kwargs)
                for choices, extra_choices in zip(result.generations, extra.generations, strict=True):
                    choices.extend(extra_choices)
            return result

    judge_options = {}
    daily_quota_exhausted = False
    if requests_per_minute:
        interval = 60 / requests_per_minute
        next_request = 0.0
        lock = asyncio.Lock()
        cooldown_until = 0.0

        async def pace_request(_request):
            # Pace HTTP requests, including retries and metrics with multiple calls.
            nonlocal next_request
            async with lock:
                while not daily_quota_exhausted and (delay := max(next_request, cooldown_until) - monotonic()) > 0:
                    await asyncio.sleep(delay)
                if daily_quota_exhausted:
                    raise RuntimeError("The judge's daily quota is exhausted.")
                next_request = monotonic() + interval

        async def respect_rate_limit(response):
            nonlocal cooldown_until, daily_quota_exhausted
            if response.status_code == 429:
                body = (await response.aread()).lower()
                if b"daily limit reached" in body:
                    daily_quota_exhausted = True
                    return
            if response.status_code == 429 or (
                response.status_code == 503 and "retry-after" in response.headers
            ):
                try:
                    wait = max(60 if response.status_code == 429 else 0,
                               float(response.headers.get("retry-after", "60")))
                except ValueError:
                    wait = 60
                cooldown_until = max(cooldown_until, monotonic() + wait)

        judge_options["http_async_client"] = httpx.AsyncClient(
            event_hooks={"request": [pace_request], "response": [respect_rate_limit]},
        )

    base_url = settings["MISTRAL_BASE_URL"]
    local_api = urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    chat_model = LocalChatOpenAI if local_api else ChatOpenAI
    judge_settings = dict(api_key=settings["MISTRAL_API_KEY"], model=judge_model, base_url=base_url,
                          temperature=0, timeout=settings["LLM_TIMEOUT_SECONDS"], max_retries=1,
                          **judge_options)
    judge = LangchainLLMWrapper(chat_model(**judge_settings))
    recall = LLMContextRecall(llm=judge)
    faithfulness = Faithfulness(llm=judge)
    factual_correctness = FactualCorrectness(llm=judge)
    if local_api:
        for prompt in (recall.context_recall_prompt, faithfulness.nli_statements_prompt,
                       factual_correctness.nli_prompt):
            schema = prompt.output_model.model_json_schema()
            local_schemas[str(schema)] = schema
    rows = run["rows"]
    versions = {"judge_model": judge_model, "ragas_version": version("ragas")}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        restore_scores(run, progress, versions, metric_names)
    run.update(versions)

    metrics = [faithfulness,
               AnswerRelevancy(llm=judge, embeddings=LangchainEmbeddingsWrapper(QuestionEmbeddings())),
               LLMContextPrecisionWithReference(llm=judge), recall,
               factual_correctness]
    metrics = [metric for metric in metrics if metric.name in metric_names]
    config = RunConfig(timeout=600, max_workers=workers, max_retries=2)
    for metric in metrics:
        metric.init(config)
    samples = [SingleTurnSample(**{key: row[key] for key in
               ("user_input", "response", "retrieved_contexts", "reference")}) for row in rows]

    async def evaluate_pending():
        slots = asyncio.Semaphore(workers)

        async def evaluate_one(metric, row, sample):
            async with slots:
                if daily_quota_exhausted:
                    return
                try:
                    value = float(await metric.single_turn_ascore(sample, timeout=config.timeout))
                except Exception as error:
                    status = getattr(error, "status_code", None)
                    details = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
                    if local_api and "ParserException" in details and str(error).strip():
                        details += f": {str(error).splitlines()[0][:240]}"
                    print(f"{row['case']['id']} {metric.name}: {details}", flush=True)
                    return
                if isfinite(value):
                    row.setdefault("ragas", {})[metric.name] = value
                    save_json(progress_path, run)
                    done = sum(len(row.get("ragas", {})) for row in rows)
                    print(f"Saved {done}/{len(rows) * len(metrics)} Ragas scores.", flush=True)

        try:
            for _attempt in range(2):
                jobs = [evaluate_one(metric, row, sample) for row, sample in zip(rows, samples, strict=True)
                        for metric in metrics if metric.name not in row.get("ragas", {})]
                if not jobs:
                    return
                await asyncio.gather(*jobs)
                if daily_quota_exhausted:
                    return
        finally:
            if "http_async_client" in judge_options:
                await judge_options["http_async_client"].aclose()

    asyncio.run(evaluate_pending())

    if not allow_partial and any(set(row.get("ragas", {})) != set(metric_names) for row in rows):
        if daily_quota_exhausted:
            raise RuntimeError("Judge daily quota reached. Use --from-capture after the quota resets.")
        raise RuntimeError("Ragas did not return all scores. Repeat with --from-capture to resume judging.")

    if allow_partial:
        summarize_scores(run, metric_names)


def restore_scores(run, progress, versions, metric_names):
    if any(progress.get(k) != run[k] for k in ("created_at", "generation_model", "embedding_model")) or any(
        progress.get(k) != value for k, value in versions.items()
    ):
        raise ValueError("Scoring checkpoint belongs to a different run. Use a new output path.")
    for row, previous in zip(run["rows"], progress["rows"], strict=True):
        if row["case"] != previous["case"] or row["response"] != previous["response"]:
            raise ValueError("Scoring checkpoint does not match the captured answers.")
        if "ragas" in previous and set(previous["ragas"]) <= set(metric_names):
            row["ragas"] = previous["ragas"]


def summarize_scores(run, metric_names):
    rows = run["rows"]
    summary = {}
    for name in metric_names:
        values = []
        missing_cases = []
        for row in rows:
            value = row.get("ragas", {}).get(name)
            if value is None:
                missing_cases.append(row["case"]["id"])
            else:
                values.append(value)
        mean = sum(values) / len(values) if values else None
        summary[name] = dict(mean=mean, scored=len(values), total=len(rows), missing_cases=missing_cases)
        display_mean = f"{mean:.4f}" if mean is not None else "N/A"
        print(f"{name}: {display_mean} ({len(values)}/{len(rows)} scored)")
    run["ragas_summary"] = summary


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--dataset", type=Path, help="Gold set JSON or Excel workbook with a Gold set sheet")
    input_group.add_argument("--from-capture", type=Path, help="Score a previous run without querying RAG again")
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    parser.add_argument("--judge-model", help="Model ID on the configured API; defaults to the RAG model")
    parser.add_argument("--resume", action="store_true", help="Resume answer collection from the output's capture")
    parser.add_argument("--judge-workers", type=int, default=2, help="Concurrent Ragas scoring jobs")
    parser.add_argument("--judge-requests-per-minute", type=int, help="Pace requests for rate-limited judge APIs")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Save available scores and per-metric coverage if judging is incomplete")
    parser.add_argument("--finalize-only", action="store_true",
                        help="Build the final JSON from a capture and its scoring checkpoint without judging")
    args = parser.parse_args()
    progress_path = args.output.with_suffix(".scoring.json")
    if args.finalize_only:
        if args.from_capture is None:
            parser.error("--finalize-only requires --from-capture.")
        if not progress_path.is_file():
            parser.error(f"Scoring checkpoint not found: {progress_path}")
        run = json.loads(args.from_capture.read_text(encoding="utf-8"))
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        versions = {key: progress[key] for key in ("judge_model", "ragas_version")}
        restore_scores(run, progress, versions, METRIC_NAMES)
        run.update(versions)
        summarize_scores(run, METRIC_NAMES)
        save_json(args.output, run)
        print(f"Saved {args.output}")
        return
    if args.judge_workers < 1:
        parser.error("--judge-workers must be positive.")
    if args.judge_requests_per_minute is not None and args.judge_requests_per_minute < 1:
        parser.error("--judge-requests-per-minute must be positive.")
    settings = load_settings()
    key, model, url = (settings[name] for name in ("MISTRAL_API_KEY", "MISTRAL_MODEL", "MISTRAL_BASE_URL"))
    if not key or key.lower() == "mock" or not model or not url:
        parser.error("Set real MISTRAL_API_KEY, MISTRAL_MODEL and MISTRAL_BASE_URL explicitly.")
    judge_model = args.judge_model or model

    if args.from_capture:
        run = json.loads(args.from_capture.read_text(encoding="utf-8"))
        if len(run["rows"]) != run.get("case_count", len(run["rows"])):
            parser.error("The capture is incomplete. Resume answer collection before scoring.")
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
                       case_count=len(cases), rows=[])
            capture_path = args.output.with_suffix(".capture.json")
            if args.resume:
                previous = json.loads(capture_path.read_text(encoding="utf-8"))
                for field in ("generation_model", "embedding_model", "top_k", "index_points", "case_count"):
                    if previous.get(field) != run[field]:
                        parser.error(f"Cannot resume: {field} differs from the capture.")
                completed = [row["case"] for row in previous["rows"]]
                if completed != cases[:len(completed)]:
                    parser.error("Cannot resume: completed cases differ from the dataset.")
                run = previous

            def checkpoint(row):
                run["rows"].append(row)
                save_json(capture_path, run)

            collect(cases[len(run["rows"]):], retriever, llm, settings, on_row=checkpoint)
            embedding_model = retriever.model
        finally:
            retriever.close()

    score(run, settings, judge_model, embedding_model,
          progress_path, args.judge_workers, args.judge_requests_per_minute,
          allow_partial=args.allow_partial)
    save_json(args.output, run)
    print(f"Scored {len(run['rows'])} questions. Saved {args.output}")


if __name__ == "__main__":
    main()
