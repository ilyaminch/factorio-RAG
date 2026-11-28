"""Offline evaluation of the existing Factorio RAG chain."""
import argparse
import json
from pathlib import Path
from src.config import load_settings
from src.rag.service import answer


def collect(cases, retriever, llm, settings):
    rows = []
    for case in cases:
        history = []
        for question in case.get('history_questions', []):
            result = answer(question, history, retriever, llm, settings)
            if result['status'] != 'ok':
                raise RuntimeError(result['error']['code'])
            history.append(dict(question=question, answer=result['answer'], sources=result['sources']))
        result = answer(case['question'], history, retriever, llm, settings)
        if result['status'] != 'ok':
            raise RuntimeError(result['error']['code'])
        rows.append(dict(user_input=case.get('standalone_question', case['question']),
                         response=result['answer'], reference=case['reference'],
                         retrieved_contexts=[c['text'] for c in result['retrieved_chunks']]))
    if not rows:
        raise ValueError('Empty evaluation dataset')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('evaluation/cases.json'))
    parser.add_argument('--output', type=Path, default=Path('evaluation/results.csv'))
    args = parser.parse_args()
    settings = load_settings()
    key, model, url = (settings.get(k) for k in ('MISTRAL_API_KEY', 'MISTRAL_MODEL', 'MISTRAL_BASE_URL'))
    if not key or key.lower() == 'mock' or not model or not url:
        parser.error('Set real MISTRAL_API_KEY, MISTRAL_MODEL and MISTRAL_BASE_URL explicitly.')
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, FactualCorrectness
    from src.database.retriever import create_retriever
    from src.rag.generation import create_llm
    cases = json.loads(args.dataset.read_text(encoding='utf-8'))
    llm = create_llm(settings)
    retriever = create_retriever(settings)
    try:
        rows = collect(cases, retriever, llm, settings)
    finally:
        retriever.close()
    judge = LangchainLLMWrapper(ChatOpenAI(api_key=key, model=model, base_url=url,
                                          temperature=0, timeout=settings['LLM_TIMEOUT_SECONDS']))
    result = evaluate(EvaluationDataset.from_list(rows), llm=judge,
                      metrics=[Faithfulness(), LLMContextPrecisionWithReference(),
                               LLMContextRecall(), FactualCorrectness()],
                      raise_exceptions=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_pandas().to_csv(args.output, index=False, encoding='utf-8-sig')
    print(result)


if __name__ == '__main__':
    main()
