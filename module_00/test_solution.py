import unittest
from unittest.mock import patch
import hello_llm as api

class Checks(unittest.TestCase):
    def test_missing(self):
        with patch.dict("os.environ", {}, clear=True):
            for fn in (api.call_gigachat, api.call_huggingface):
                with self.assertRaises(ValueError):
                    fn("test")

    def test_providers(self):
        with patch.dict("os.environ", {"GIGACHAT_CREDENTIALS":"test", "HF_API_KEY":"test"}), \
                patch.object(api,"GigaChat") as gc, patch.object(api,"OpenAI") as hf:
            for reply in [gc.return_value.__enter__.return_value.chat.return_value,
                          hf.return_value.chat.completions.create.return_value]:
                reply.choices[0].message.content = "ok"
                reply.usage.total_tokens = 20
            for fn in (api.call_gigachat, api.call_huggingface):
                result = fn("test")
                self.assertEqual((result["answer"], result["tokens"]), ("ok", 20))
                self.assertGreaterEqual(result["latency"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
