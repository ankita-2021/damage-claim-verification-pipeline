# Damage Claim Verification — Agentic AI Pipeline

An end-to-end AI pipeline that verifies visual damage claims for insurance/warranty use cases using a multi-agent architecture built with LangGraph, LangChain, ChromaDB RAG, and Gemini Flash VLM.

Built as part of the **HackerRank Orchestrate Hackathon (June 2026)**.

---

## What it does

Given a damage claim (image + chat transcript + user history), the system decides whether the submitted images **support**, **contradict**, or provide **not enough information** to verify the claim.

Supports three object types: `car`, `laptop`, `package`

---

## Architecture — 5-Agent LangGraph Pipeline

```
Input (CSV row + Images)
        ↓
Agent 1 — ClaimExtractor      Extract core damage claim from conversation (LangChain + Gemini)
        ↓
Agent 2 — EvidenceRetriever   Retrieve relevant evidence rules via RAG (ChromaDB)
        ↓
Agent 3 — VLMAnalyzer         Analyze images against claim (Gemini Flash VLM)
        ↓
Agent 4 — RiskAssessor        Merge risk flags from VLM + user history (rule-based)
        ↓
Agent 5 — DecisionMaker       Validate and assemble final structured output
        ↓
Output CSV
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Agentic orchestration | LangGraph |
| LLM chaining | LangChain + langchain-google-genai |
| Vision Language Model | Gemini 2.5 Flash (VLM) |
| Vector DB / RAG | ChromaDB + sentence-transformers |
| Data processing | Pandas |
| Environment | Python 3.12 |

---

## RAG — How it works

Evidence requirements and user history are indexed into **ChromaDB** using `all-MiniLM-L6-v2` embeddings. For each claim, Agent 2 retrieves only the relevant rules via vector similarity search — instead of passing the entire CSV to the model every time.

---

## Output fields

| Field | Meaning |
|---|---|
| `claim_status` | `supported` / `contradicted` / `not_enough_information` |
| `issue_type` | `dent`, `scratch`, `crack`, `glass_shatter`, etc. |
| `object_part` | Damaged part of car / laptop / package |
| `severity` | `none` / `low` / `medium` / `high` / `unknown` |
| `risk_flags` | Image quality, fraud, history risk flags |
| `evidence_standard_met` | Whether minimum evidence requirements were met |
| `supporting_image_ids` | Which image IDs support the decision |

---

## Setup

```bash
pip install langgraph langchain langchain-google-genai chromadb sentence-transformers python-dotenv pandas pillow
```

Create a `.env` file:
```
GEMINI_API_KEY=your_key_here
```

---

## Run

```bash
# Evaluate on sample data
python langgraph_pipeline.py sample

# Run on full test set
python langgraph_pipeline.py test
```

---

## Dataset

Dataset provided by HackerRank Orchestrate Hackathon (June 2026).
Not included in this repository due to competition terms.

---

## Project structure

```
code/
├── langgraph_pipeline.py   # Main agentic pipeline (LangGraph + RAG + VLM)
├── main.py                 # Original baseline pipeline (Gemini Flash)
├── prompts.py              # System prompt and claim prompt builder
└── evaluation/
    ├── main.py             # Evaluation script
    └── sample_output.csv   # Model predictions on sample data
```

---

## Key design decisions

- **LangGraph over simple chaining** — conditional agent flow, each agent has a single responsibility
- **RAG over full CSV injection** — reduces token usage, retrieves only relevant evidence rules per claim
- **Resume logic** — pipeline saves after every row; safe to restart after rate limit hits
- **Rule-based RiskAssessor** — no extra LLM call needed for risk flag merging
- **Gemini 2.5 Flash** — best free-tier VLM for multimodal image + text analysis
