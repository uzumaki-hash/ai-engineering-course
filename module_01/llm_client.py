"""Параметры запроса и переключение на резервный API."""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from gigachat import GigaChat
from openai import OpenAI

import token_tracker
import local_llm

# Ключи берутся из .env в корне проекта (создан в Занятии 1)
load_dotenv(Path(__file__).parent.parent / ".env")


# ====================================================================
#  НАСТРОЙКИ СТУДЕНТА — меняй только этот блок
# ====================================================================

MY_QUESTION = "Как проверить качество поиска по базе инструкций? Предложи три метрики, объясни их смысл и приведи пример расчёта каждой."

TEMPERATURE = 0.0

MAX_TOKENS = 500

SYSTEM_PROMPT = "Ты терпеливый наставник стажёра. Объясняй термины простыми словами и приводи примеры."


# ====================================================================
#  КОД НИЖЕ УЖЕ РАБОТАЕТ — менять не нужно, но прочитай его
# ====================================================================

def call_gigachat(question: str) -> dict:
    """Спрашивает GigaChat. Возвращает ответ, токены и причину остановки."""
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise ValueError("GIGACHAT_CREDENTIALS не найден в .env")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    with GigaChat(
        credentials=credentials,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=True,
    ) as client:
        response = client.chat({
            "messages": messages,
            "model": "GigaChat-2",
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        })

    usage = response.usage
    token_tracker.record("GigaChat", usage.prompt_tokens, usage.completion_tokens)

    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "finish_reason": response.choices[0].finish_reason,
    }


def call_huggingface(question: str) -> dict:
    """Спрашивает HuggingFace — резервный провайдер. Тот же формат ответа."""
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        raise ValueError("HF_API_KEY не найден в .env")

    client = OpenAI(api_key=api_key, base_url="https://router.huggingface.co/v1")
    model = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

    response = client.chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )

    usage = response.usage
    token_tracker.record("HuggingFace", usage.prompt_tokens, usage.completion_tokens)

    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "finish_reason": response.choices[0].finish_reason,
    }


def ask_llm(question: str) -> tuple:
    start = time.perf_counter()
    try:
        result = call_gigachat(question)
        provider = "GigaChat"
    except Exception as error:
        print(f"GigaChat недоступен ({type(error).__name__}). Пробую HuggingFace.")
        try:
            result = call_huggingface(question)
            provider = "HuggingFace"
        except Exception as backup_error:
            if getattr(backup_error, "status_code", None) != 402 or not local_llm.available():
                raise
            print("Hugging Face API вернул HTTP 402. Запускаю локальный резерв.")
            result = local_llm.ask_local(question, max_tokens=MAX_TOKENS)
            provider = "Qwen2.5-1.5B-Instruct, локально"
    return result, provider, time.perf_counter() - start


def main():
    if not MY_QUESTION:
        print("Вопрос не задан.")
        return

    print("=" * 60)
    print("ВЫЗОВ LLM")
    print("=" * 60)
    print(f"Вопрос      : {MY_QUESTION}")
    print(f"temperature : {TEMPERATURE}")
    print(f"max_tokens  : {MAX_TOKENS}")
    print(f"роль        : {SYSTEM_PROMPT}")
    print()

    try:
        result, provider, latency = ask_llm(MY_QUESTION)
    except Exception as e:
        print(f"Оба провайдера недоступны: {type(e).__name__}")
        return

    print(f"[{provider}] ответил за {latency:.2f} сек.")
    print()
    print(f"Ответ: {result['answer']}")
    print()
    print(f"Токены: {result['total_tokens']} "
          f"(вход: {result['prompt_tokens']}, выход: {result['completion_tokens']})")
    print(f"finish_reason: {result['finish_reason']}")

    if result["finish_reason"] == "length":
        print("  ^ ответ обрезан по лимиту max_tokens — увеличь MAX_TOKENS")


if __name__ == "__main__":
    main()
