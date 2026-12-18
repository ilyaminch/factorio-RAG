# RAG evaluation

`cases.json` contains 20 English questions for the 3,271-chunk local index. It retains the original ten questions and adds ten across crafting, logistics, power and production. One missing Q07 label was replaced with the Scrap characteristics chunk, which explicitly lists both 1% outputs.

[`results.xlsx`](results.xlsx) compares the previous lexical reranker with the current search, which adds item synonyms and boosts recipes that produce the item asked about. Both versions use the same 3,271-chunk index and K=4.

| Set | Recall@4 before → after | Precision@4 before → after |
| --- | ---: | ---: |
| Original 20 | 71.25% → 81.25% | 35.00% → 40.00% |
| Holdout 12 | 66.67% → 100.00% | 18.75% → 33.33% |

The holdout questions and gold IDs were fixed before testing. The ranking was not tuned on that set. It is a small targeted sample. The search comparison uses the annotated standalone wording for the follow-up to isolate retrieval from query rewriting.

```powershell
python -m analytics.compare_retrieval
python -m analytics.compare_retrieval --dataset analytics/cases-holdout.json --output data/retrieval-holdout.json
```

## Live RAGAS report

The current workbook contains the completed 20-question run on the 3,271-chunk index. It records all 20 answers, 80 retrieved chunks and 100 RAGAS scores. Both generation and judging used `deepseek/deepseek-v4.1-flash:free` through Sandbase. The `Historical` sheets preserve the earlier ten-question run on 3,285 chunks.

| RAGAS metric | Mean |
| --- | ---: |
| Faithfulness | 0.933 |
| Answer Relevancy | 0.968 |
| Context Precision with Reference | 0.853 |
| Context Recall | 0.975 |
| Factual Correctness | 0.334 |

Using the actual search queries from the live run, Recall@4 was 0.8125, Precision@4 was 0.4000, and MRR@4 was 0.7250. Context Recall measures coverage of reference claims, while Recall@4 here measures exact annotated chunk IDs.

The script calls the same RAG service as the Streamlit app. It sends the original user question and any earlier turn to the chain. For the follow-up, Ragas compares the answer to the annotated standalone question. The actual rewritten query is saved separately so it can be checked.

The updated evaluator scores Faithfulness, Answer Relevancy, context precision and recall with references, and Factual Correctness. Answer Relevancy uses E5. MRR, Recall@4 and Precision@4 are computed separately from annotated chunk IDs.

For each question, the gold labels were reviewed against the indexed text. Candidates came from the top 18 E5 results, a keyword and value search across all 3,285 chunks, and the original labels. The final set keeps two to four passages per question, one from each selected article. It favors passages that state the answer directly, contain the recipe or show a worked example. Overlapping copies and repeated tables were left out. Ranking was not a selection criterion.

The three retrieval metrics compare exact IDs against this small reference set. An unlisted passage may still answer the question correctly. A `No` in `Gold ID?` means the passage is absent from the reference set; it is not a judgment that the passage is useless.

To run the expanded evaluation, use a separate Python 3.11 or 3.12 environment and the Qdrant index with the annotated chunk IDs. Embedded Qdrant permits one process per index directory, so use a copy when the app is running. Set `QDRANT_PATH`, `FASTEMBED_CACHE_PATH`, `MISTRAL_BASE_URL`, `MISTRAL_MODEL` and a private `MISTRAL_API_KEY` in the environment. From the repository root:

```powershell
python -m pip install -r requirements-evaluation.txt
python -m analytics.evaluate --dataset analytics/cases.json --output data/ragas-results.json
```

The script accepts a workbook with a `Gold set` sheet or the JSON annotations. It saves each answer in the capture as it is collected. If collection stops, add `--resume` to the same command. To resume judging without regenerating answers, use `--from-capture data/ragas-results.capture.json` with the same output path and judge. The scorer reuses saved metrics. Use `--judge-requests-per-minute` to pace requests to rate-limited providers. The final JSON includes the scores and contexts.

The generation model is also the default judge. If a separate judge is available at the same endpoint, select it with `--judge-model`.

## Relevance audit

The audit reviewed the union of the frozen top-four results from both search versions. For the original 20 questions it also included the captured live results. The review retained the original labels and added 16 supported question–chunk pairs across the 20 original and 12 holdout questions. [Relevance decisions](relevance-audit.json)

| Set | Precision@4 before → after, original labels | Precision@4 before → after, audited labels |
| --- | ---: | ---: |
| Original 20 | 35.00% → 40.00% | 46.25% → 55.00% |
| Holdout 12 | 18.75% → 33.33% | 27.08% → 41.67% |

These are pooled judgments, limited to the inspected candidates. The original workbook scores remain available alongside the audit.

```powershell
python -m analytics.compare_retrieval --output data/item-hints-original.json
python -m analytics.compare_retrieval --dataset analytics/cases-holdout.json --output data/item-hints-holdout.json
python -m analytics.rescore_relevance
```

The rescore command also reads `data/ragas-item-hints.json` from the saved 20-question live run.


## Independent factual audit

The factual audit selects the 11 original zero scores and uses the exact saved answers and references. The workbook keeps both judges' scores and manual observations side by side. These 11 cases were selected for review, so their mean is not a replacement for the original 20-question mean.

```powershell
python -m analytics.rejudge_zeroes --source data/ragas-item-hints.json --output data/factual-rejudge-gpt.json --judge-model gpt-6-luna
```

The command uses the configured judge API and resumes its own scoring checkpoint on retry.


The completed recheck used `gpt-6-luna`. It moved 3 of 11 scores above zero (Q02: 0.17, Q14: 1.00, Q20: 0.50). The mean on this selected subset was 0.152. An extra Q14 diagnostic with the same model returned 0.00 because the entailment checks differed by direction; it is noted in the workbook and excluded from the official recheck score. The original RAGAS scores and averages are preserved.
