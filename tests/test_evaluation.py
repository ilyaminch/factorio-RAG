import unittest
from unittest.mock import patch
from analytics.evaluate import collect, retrieval_scores


class EvaluationTests(unittest.TestCase):
    def test_retrieval_counts_unique_gold_hits_within_k(self):
        hits = [{"chunk_id": value} for value in ("noise", "a", "a", "noise2", "b")]
        scores = retrieval_scores(hits, ["a", "b"], k=4)
        self.assertEqual(scores["first_relevant_rank"], 2)
        self.assertEqual(scores["reciprocal_rank"], 0.5)
        self.assertEqual(scores["recall_at_k"], 0.5)
        self.assertEqual(scores["precision_at_k"], 0.25)
        self.assertEqual(retrieval_scores(hits, ["b"], k=4)["reciprocal_rank"], 0)

    @patch('analytics.evaluate.answer')
    def test_followup(self, answer):
        answer.side_effect = [dict(status='ok', answer='steel', sources=[]),
                              dict(status='ok', answer='iron', search_query='rewritten',
                                   retrieved_chunks=[{'chunk_id': 'gold', 'text': 'context'}])]
        case = dict(id='Q01', question='How?', history_questions=['What?'],
                    standalone_question='How is steel made?', reference='iron', gold_chunk_ids=['gold'])
        rows = collect([case], None, None, {'TOP_K': 4})
        self.assertEqual(rows[0]['user_input'], 'How is steel made?')
        self.assertEqual(rows[0]['retrieved_contexts'], ['context'])
        self.assertEqual(rows[0]['search_query'], 'rewritten')
        self.assertEqual(answer.call_args.args[1][0]['answer'], 'steel')

    @patch('analytics.evaluate.answer', return_value={'status':'error','error':{'code':'LLM_ERROR'}})
    def test_failure(self, answer):
        with self.assertRaisesRegex(RuntimeError, 'LLM_ERROR'):
            collect([dict(id='Q01', question='What?', reference='answer')], None, None, {})
