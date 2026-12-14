import unittest
from unittest.mock import patch
import llm_client as api

class Checks(unittest.TestCase):
    def test_primary(self):
        with patch.object(api,"call_gigachat",return_value={"answer":"a"}), patch.object(api,"call_huggingface") as backup:
            self.assertEqual(api.ask_llm("q")[:2], ({"answer":"a"},"GigaChat"))
            backup.assert_not_called()

    def test_backup(self):
        with patch.object(api,"call_gigachat",side_effect=TimeoutError), patch.object(api,"call_huggingface",return_value={}) as backup:
            self.assertEqual(api.ask_llm("q")[:2], ({},"HuggingFace"))
            backup.assert_called_once_with("q")

    def test_local_backup(self):
        exc = RuntimeError("payment required")
        exc.status_code = 402
        with patch.object(api,"call_gigachat",side_effect=TimeoutError), \
                patch.object(api,"call_huggingface",side_effect=exc), \
                patch.object(api.local_llm,"available",return_value=True), \
                patch.object(api.local_llm,"ask_local",return_value={"answer":"test"}) as local:
            result, name, _ = api.ask_llm("q")
            local.assert_called_once_with("q",max_tokens=api.MAX_TOKENS)
            self.assertIn("локально", name)
            self.assertEqual(result["answer"], "test")

    def test_unavailable(self):
        with patch.object(api,"call_gigachat",side_effect=TimeoutError), patch.object(api,"call_huggingface",side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                api.ask_llm("q")


if __name__ == "__main__":
    unittest.main(verbosity=2)
