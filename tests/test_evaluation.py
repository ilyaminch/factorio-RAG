import unittest
from unittest.mock import patch
from src.rag.evaluation import collect

class EvaluationTests(unittest.TestCase):
    @patch('src.rag.evaluation.answer')
    def test_followup(self, answer):
        answer.side_effect = [dict(status='ok', answer='steel', sources=[]),
                              dict(status='ok', answer='iron', retrieved_chunks=[{'text':'context'}])]
        rows = collect([dict(question='How?', history_questions=['What?'], standalone_question='How is steel made?', reference='iron')], None, None, {})
        self.assertEqual(rows[0]['user_input'], 'How is steel made?')
        self.assertEqual(rows[0]['retrieved_contexts'], ['context'])
        self.assertEqual(answer.call_args.args[1][0]['answer'], 'steel')

    @patch('src.rag.evaluation.answer', return_value={'status':'error','error':{'code':'LLM_ERROR'}})
    def test_failure(self, answer):
        with self.assertRaisesRegex(RuntimeError, 'LLM_ERROR'):
            collect([dict(question='What?', reference='answer')], None, None, {})
