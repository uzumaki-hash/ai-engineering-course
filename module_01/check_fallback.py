"""Проверка отключения основного провайдера без изменения .env."""
import os
import llm_client as api


if __name__ == "__main__":
    api.MY_QUESTION = "Чем точность поиска отличается от полноты? Приведи один числовой пример в двух предложениях."
    api.MAX_TOKENS = 180
    print("Основной провайдер отключён только для текущего процесса.")
    os.environ.pop("GIGACHAT_CREDENTIALS", None)
    try:
        api.call_gigachat(api.MY_QUESTION)
    except ValueError as exc:
        print(f"Прямой вызов GigaChat завершился ошибкой: {exc}")
    api.main()
