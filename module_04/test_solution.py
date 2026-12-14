import unittest
from unittest.mock import patch
from types import SimpleNamespace
import evaluate_rag as ev
import rag_assistant as rag

def hit(code, date="", score=0.8):
    return SimpleNamespace(score=score,payload={"doc_id":code,"date":date,"text":"текст","page":2})

class Checks(unittest.TestCase):
    def test_context(self):
        context = rag.format_context([hit("DOC")])
        self.assertIn("[1] Источник: DOC, стр. 2",context)
        self.assertIn(rag.REFUSAL_TEXT,rag.build_prompt("q",context)[0]["content"])
        self.assertTrue(rag.confidence_gate([hit("a",score=rag.MIN_SCORE)]))
        self.assertFalse(rag.confidence_gate([]))
        with patch.object(rag,"search",return_value=[hit("a",score=0.2)]), patch.object(rag,"ask_model") as ask:
            self.assertEqual(rag.answer(None,None,"q","a")["answer"],rag.REFUSAL_TEXT)
            ask.assert_not_called()

    def test_classification(self):
        for known,answer,sources,label in [
                (False,rag.REFUSAL_TEXT,[],"ok"), (False,"факт",[],"hallucination"),
                (True,rag.REFUSAL_TEXT,[],"over_refusal"), (True,"факт",[],"retrieval_error"),
                (True,"другое",["d"],"generation_error"),(True,"Факт",["d"],"ok")]:
            q = dict(in_corpus=known,expected=["d"],must_contain="факт")
            self.assertEqual(ev.classify(q,[],dict(answer=answer,sources=sources)),label)

    def test_versions(self):
        hits = [hit("A-OLD","2022"),hit("B"),hit("A","2024"),hit("A","2024")]
        self.assertEqual(ev.resolve_conflicts(hits),hits[1:])

    def test_judge(self):
        import json
        data = dict(answer_relevance="high", context_relevance="high",answer_faithfulness="high",
                    overall_verdict="ok",reason="Подтверждено")
        with patch.object(ev,"ask_model",side_effect=[json.dumps(data),"не JSON"]):
            self.assertEqual(ev.llm_judge("q","c","a"),data)
            self.assertEqual(ev.llm_judge("q","c","a")["overall_verdict"],"error")

    def test_restore(self):
        with patch.object(ev.ingestion,"build_index",return_value=({"chunks":1},[])) as build, \
                patch.object(ev,"run_eval",side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                ev.sweep_chunking(None,None,"a")
            self.assertEqual(build.call_count,2)
            self.assertEqual((ev.ingestion.CHUNK_SIZE,ev.ingestion.OVERLAP),(600,150))


if __name__ == "__main__":
    unittest.main(verbosity=2)
