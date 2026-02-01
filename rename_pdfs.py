import re
import sys
from pathlib import Path

import pymupdf
from openai import OpenAI

from src.config import Settings

sys.stdout.reconfigure(encoding="utf-8")

INVALID_CHARS = re.compile(r'[<>:"/\\|?*]')

settings = Settings()
client = OpenAI(api_key=settings.openai_api_key)

SYSTEM_PROMPT = (
    "You are a research paper title extractor. "
    "Given the first page text of a PDF, return ONLY the exact title of the paper. "
    "No quotes, no explanation, no extra text. Just the title."
)


def get_first_page_text(pdf_path):
    """Extract the first page text from a PDF."""
    doc = pymupdf.open(pdf_path)
    text = doc[0].get_text().strip()
    doc.close()
    return text[:2000]


def extract_title_with_llm(first_page_text):
    """Ask the LLM to identify the paper title from first page text."""
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": first_page_text},
        ],
    )
    return response.choices[0].message.content.strip()


def clean_filename(title):
    """Turn a title string into a safe filename with underscores."""
    title = INVALID_CHARS.sub("", title)
    title = title.replace(" ", "_")
    title = re.sub(r'_+', '_', title)
    title = title.strip("_. ")
    if len(title) > 150:
        title = title[:150].rsplit("_", 1)[0]
    return title + ".pdf"


data_dir = Path("data")

for pdf in sorted(data_dir.glob("*.pdf")):
    text = get_first_page_text(pdf)
    title = extract_title_with_llm(text)

    if not title:
        print(f"Skipped (no title): {pdf.name}")
        continue

    new_name = clean_filename(title)
    if new_name == pdf.name:
        print(f"Already named: {pdf.name}")
        continue

    new_path = pdf.with_name(new_name)
    if new_path.exists():
        print(f"Skipped (target exists): {pdf.name} -> {new_name}")
        continue

    pdf.rename(new_path)
    print(f"{pdf.name} -> {new_name}")
