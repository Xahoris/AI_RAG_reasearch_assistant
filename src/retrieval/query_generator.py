"""Generates multiple search sub-queries from a single user question."""

import openai

from src.config import Settings

QUERY_GENERATION_PROMPT = """\
You are a helpful research assistant. Given a user question, generate {n} distinct \
search queries that would help find relevant information to answer the question.

Each query should approach the topic from a different angle or focus on a different \
aspect of the question. Output one query per line, with no numbering or bullet points.

User question: {question}
"""


def generate_sub_queries(
    question: str,
    settings: Settings | None = None,
) -> list[str]:
    """Generate sub-queries for multi-query retrieval.

    Calls GPT to produce N-1 alternative search queries, then prepends the
    original question as the first element. Returns a list of N queries total.
    """
    settings = settings or Settings()
    num_to_generate = settings.num_sub_queries - 1

    if num_to_generate <= 0:
        return [question]

    client = openai.OpenAI(api_key=settings.openai_api_key)
    prompt = QUERY_GENERATION_PROMPT.format(
        n=num_to_generate,
        question=question,
    )

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = response.choices[0].message.content or ""
    generated = [
        line.strip() for line in raw_text.strip().splitlines() if line.strip()
    ]

    return [question] + generated[:num_to_generate]
