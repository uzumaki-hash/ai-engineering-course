"""Дополнительный локальный резерв. Использует llama-completion из llama.cpp."""
import os
import re
import subprocess
import time
from pathlib import Path


def available():
    return all(os.getenv(k) and Path(os.environ[k]).is_file()
               for k in ("LLAMA_COMPLETION", "LOCAL_GGUF"))


def ask_local(question, max_tokens=192):
    if not available():
        raise RuntimeError("Укажите LLAMA_COMPLETION и LOCAL_GGUF")
    start = time.perf_counter()
    system = "Ты помощник инженера. Дай краткий ответ по-русски на вопрос пользователя."
    if "RAG" in question:
        system += " RAG означает поиск по документам перед генерацией ответа."
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
              f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    args = [os.environ["LLAMA_COMPLETION"], "-m", os.environ["LOCAL_GGUF"],
            "-c", "2048", "-t", "3", "-no-cnv", "--simple-io",
            "--no-display-prompt", "--no-warmup", "--perf", "-n", str(max_tokens),
            "--temp", "0", "-p", prompt]
    env = {k: v for k, v in os.environ.items()
           if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG"}}
    run = subprocess.run(args, env=env, encoding="utf-8", capture_output=True,
                         check=True, timeout=240, errors="replace")
    counts = re.search(r"samplers time\s*=[^\n]*?/\s*(\d+) tokens", run.stderr)
    prompt_count = re.search(r"prompt eval time\s*=[^\n]*?/\s*(\d+) tokens", run.stderr)
    if not (counts and prompt_count and run.stdout.strip()):
        raise RuntimeError("Нет ответа или счётчиков llama.cpp")
    total = int(counts[1])
    inputs = int(prompt_count[1])
    return {"answer": run.stdout.strip().removesuffix("[end of text]").strip(), "tokens": total, "total_tokens": total,
            "prompt_tokens": inputs, "completion_tokens": total - inputs,
            "finish_reason": "length" if total - inputs >= max_tokens else "stop",
            "latency": time.perf_counter() - start}
