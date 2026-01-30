# AI Research Assistant CLI with RAG - Product Requirements Document (PRD)

## 1. Overview

**Project Name:** AI Research Assistant CLI with RAG (ARA-CLI-RAG)

**Purpose:**
ARA-CLI-RAG is a command-line interface tool designed to enable researchers and engineers to query multiple scientific PDFs efficiently. It leverages a **Retrieval-Augmented Generation (RAG)** pipeline to retrieve relevant passages from PDF documents and synthesize concise answers using a Large Language Model (LLM), including source citations.

**Scope:**

* Local CLI tool for querying PDFs.
* Storage of embeddings in ChromaDB.
* Use of OpenAI GPT-4 API (or equivalent) for answer synthesis.
* No web interface or LangChain dependency in this initial version.

**Audience:**

* Researchers, engineers, and data scientists who work with scientific papers.
* Developers training and testing RAG pipelines.

## 2. Goals and Objectives

**Primary Goal:**
Enable rapid retrieval and synthesis of information from scientific PDFs via CLI using a RAG pipeline.

**Secondary Goals:**

* Train users on a DIY RAG pipeline.
* Provide clear citations for all retrieved information.
* Enable ingestion and retrieval from multiple PDFs.

**Success Criteria:**

* CLI query response time < 5 seconds for ~10 PDFs.
* Retrieval precision ≥ 70% on a benchmark set of questions.
* Fully functional RAG pipeline without external frameworks like LangChain.

## 3. Assumptions & Decisions

| Area            | Decision                   | Reason                                           | Alternatives                                                |
| --------------- | -------------------------- | ------------------------------------------------ | ----------------------------------------------------------- |
| Interface       | CLI only                   | Simple, lightweight for training purposes        | Web or desktop GUI later                                    |
| Vector Database | ChromaDB                   | Easy local deployment, supports embeddings       | FAISS or Milvus (more complex)                              |
| Chunk Size      | ~300 tokens per passage    | Balance retrieval granularity and LLM input size | Smaller or larger chunks for precision/performance tradeoff |
| LLM             | OpenAI GPT-4 API           | High quality and simplicity for MVP              | Self-hosted LLaMA-2 for offline usage                       |
| LangChain       | Not used                   | To train developers on raw RAG pipeline          | Include LangChain for orchestration in later versions       |
| Citations       | Page number + text snippet | Ensure traceability                              | Just PDF name or overall citation                           |

## 4. Architecture

```
[CLI Input] --> [Agent Python CLI]
      |
      +--> PDF ingestion & chunking
      |       - Extract text + page numbers
      |       - Clean and split into passages (~300 tokens)
      |
      +--> Embeddings
      |       - Generate embeddings using OpenAI API or HuggingFace
      |       - Store passages + metadata in ChromaDB
      |
      +--> Retrieval (RAG)
      |       - Embed question
      |       - Search top-k relevant passages in ChromaDB
      |
      +--> LLM synthesis
              - Input: top-k passages + question
              - Output: concise answer + citations
      |
      v
[CLI Output]
```

## 5. Technical Stack

* **Language:** Python
* **Data Validation:** Pydantic
* **PDF Parsing:** PyMuPDF (fitz)
* **Vector Database:** ChromaDB
* **Embeddings:** OpenAI embeddings or HuggingFace SentenceTransformers
* **LLM:** OpenAI GPT-4 API
* **CLI Framework:** argparse or Typer
* **Directory Structure:**

```
ai-research-assistant-cli-rag/
├─ agent.py             # CLI orchestrator (entry point)
├─ src/
│  ├─ ingestion/        # PDF parsing and chunking
│  ├─ embeddings/       # Embeddings and ChromaDB interaction
│  ├─ retrieval/        # Retrieval of relevant passages (RAG)
│  ├─ llm/              # LLM wrapper and prompt management
│  └─ utils/            # Helper functions
├─ tests/               # Unit tests
├─ data/                # PDF files for ingestion
└─ README.md
```

## 6. Functional Requirements

* Ingest PDFs from the `data/` folder.
* Chunk PDF text into passages with metadata.
* Store embeddings in ChromaDB.
* Accept user questions via CLI input.
* Retrieve top-k relevant passages using RAG.
* Synthesize a concise answer with source citations using LLM.
* Output answer in CLI with clear citations.

## 7. Non-Functional Requirements

* Response time: < 5 seconds per query for ~10 PDFs.
* Accuracy: ≥ 70% retrieval precision on test queries.
* Extensible pipeline to add new PDFs incrementally.
* Local deployment without web server dependency.

## 8. Roadmap

### MVP

* CLI input/output
* PDF ingestion and chunking
* Embedding generation and ChromaDB storage
* Question retrieval and LLM synthesis via RAG
* Citation output

### V1

* Batch PDF ingestion
* Improved prompt design for LLM
* Logging of questions and responses
* Basic performance metrics

### V2

* Self-hosted LLM support
* Retrieval scoring optimization
* Multi-document summaries
* CLI improvements and extended metadata handling

## 9. Risks & Mitigations

* **PDF Parsing Failures:** Malformed PDFs may result in missing content. Mitigation: fallback parsing strategies.
* **LLM Hallucinations:** Answers may be incorrect. Mitigation: include source snippets and explicit citations.
* **Embedding Storage Limits:** ChromaDB may have local storage limits. Mitigation: batch ingestion and pruning strategies.
* **CLI Usability:** Non-technical users may struggle. Mitigation: clear CLI documentation and help commands.

## 10. Future Enhancements

* Multi-format support (Word, HTML, slides).
* GUI or web interface.
* Offline self-hosted LLMs.
* Advanced retrieval scoring and filtering.
* Multi-language support.
* Feedback loop to refine prompts and retrieval.

