# RAG evaluation

`results.xlsx` contains the gold set and a real run of the Factorio Wiki RAG chain. The four sheets show the scores, the answers, the retrieved chunks in rank order, and the ten annotated questions. Questions and reference answers are in English. `cases.json` is the text copy of the gold set for Git review.

The script calls the same RAG service as the Streamlit app. It sends the original user question and any earlier turn to the chain. For the follow-up, Ragas compares the answer to the annotated standalone question. The actual rewritten query is saved separately so it can be checked.

Ragas scores Faithfulness and Answer Relevancy. Answer Relevancy uses the same E5 embedding model as the project. MRR, Recall@4 and Precision@4 use the IDs of annotated relevant chunks. Precision@4 is the share of the top four results that matches those IDs.

For each question, the gold labels were reviewed against the indexed text. Candidates came from the top 18 E5 results, a keyword and value search across all 3,285 chunks, and the original labels. The final set keeps two to four passages per question, one from each selected article. It favors passages that state the answer directly, contain the recipe or show a worked example. Overlapping copies and repeated tables were left out. Ranking was not a selection criterion.

The three retrieval metrics compare exact IDs against this small reference set. An unlisted passage may still answer the question correctly. A `No` in `Gold ID?` means the passage is absent from the reference set; it is not a judgment that the passage is useless.

To repeat the run, use a separate Python 3.11 environment and a copy of the Qdrant index with the annotated chunk IDs. Embedded Qdrant permits one process per index directory, so use a copy when the app is running. Set `QDRANT_PATH`, `FASTEMBED_CACHE_PATH`, `MISTRAL_BASE_URL`, `MISTRAL_MODEL` and a private `MISTRAL_API_KEY` in the environment. From the repository root:

```powershell
python -m pip install -r requirements-evaluation.txt
python -m analytics.evaluate --dataset analytics/results.xlsx --output analytics/results.json
```

The script accepts the `Gold set` sheet or `analytics/cases.json`. It writes a JSON capture before calling Ragas and saves the scores and full contexts in the final JSON. If judging fails after retrieval, rerun with `--from-capture analytics/results.capture.json` instead of `--dataset`. The submitted workbook is a snapshot of the completed run.

The configured generation model is also used as the judge by default. If a separate judge is available at the same endpoint, pass its model ID with `--judge-model`. The workbook records both models and the input set. Ten questions are enough to illustrate this run, but their results do not estimate performance across the whole Wiki.
