"""Семь запросов к основному API с одним и тем же вопросом."""
import llm_client as client

def main():
    mentor = client.SYSTEM_PROMPT
    strict = "Ты строгий специалист по поиску. Дай краткое техническое заключение с формулами."
    for temperature, limit, role in [(0.0,500,mentor)]*2 + [(1.0,500,mentor)]*2 + [
            (0.0,50,mentor), (0.0,500,strict), (0.0,500,mentor)]:
        client.TEMPERATURE, client.MAX_TOKENS, client.SYSTEM_PROMPT = temperature, limit, role
        client.main()

if __name__ == "__main__":
    main()
