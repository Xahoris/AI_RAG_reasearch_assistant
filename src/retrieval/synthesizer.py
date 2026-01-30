"""LLM-based answer synthesis from retrieved passages."""

import openai

from src.config import Settings
from src.retrieval.models import RetrievalResult, SynthesisResponse

SYSTEM_PROMPT = """\
You are an expert assistant that answers user questions using only the provided retrieved context.

You will be given:
- A user question
- A set of retrieved passages from documents

Your task:
- Synthesize the information from all passages into a coherent, accurate answer.
- Combine overlapping or complementary information.
- Do NOT copy passages verbatim; rewrite in your own words.
- Do NOT introduce information that is not supported by the context.
- If the context does not contain enough information, say so clearly.

Guidelines:
- Prioritize factual accuracy over completeness.
- Resolve contradictions if possible; otherwise, mention uncertainty.
- Structure the answer clearly and logically.
- Be concise but thorough.
- Do not reference the existence of "documents", "passages", or "context" in the final answer.
"""


def _build_context(sources: list[RetrievalResult]) -> str:
    """Format retrieved passages into a numbered context block."""
    blocks: list[str] = []
    for i, source in enumerate(sources, start=1):
        header = f"[{i}] {source.source_pdf}, p.{source.page_number}"
        blocks.append(f"{header}\n{source.text}")
    return "\n\n".join(blocks)


def synthesize(
    question: str,
    sources: list[RetrievalResult],
    settings: Settings | None = None,
) -> SynthesisResponse:
    """Call the LLM to synthesize an answer from retrieved passages."""
    settings = settings or Settings()
    context = _build_context(sources)

    user_message = f"Passages:\n{context}\n\nQuestion: {question}"

    client = openai.OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer = response.choices[0].message.content or ""

    return SynthesisResponse(
        question=question,
        answer=answer,
        sources=sources,
    )
