# Finance AI Agent — IronLabs Hackathon Submission
**By Noor Chadha | IronLabs 2025**

---

## What this agent does

Takes a financial question, fetches live web evidence, then answers using a domain-expert LLM — turning a blind inference call into a grounded, retrieval-augmented answer.

---

## Architecture

```
test.json (23 questions)
      │
      ▼
[1] Query Builder
    Extract: tickers (NASDAQ/NYSE), years, KPI keywords
    Build: targeted search string
      │
      ▼
[2] DuckDuckGo Search  (no API key — zero cost)
    Serialised via asyncio.Semaphore(1) + 1–2.5s jitter
    Primary:  Instant Answer API (structured snippets)
    Fallback: HTML scrape (richer results)
      │
      ▼
[3] Context Injection
    Prepend "=== RETRIEVED CONTEXT ===" block to question
    LLM is instructed to prioritise this over training memory
      │
      ▼
[4] IronaAI LLM — qwen/qwen3.5-9b
    irona.completion() run in asyncio.to_thread
    CONCURRENT_REQUESTS = 5 (parallel across questions)
      │
      ▼
submission.json (23 answers, same order as input)
```

---

## Key design decisions

| Decision | Rationale |
|---|---|
| DDG instead of paid search | Zero cost, no signup, sufficient snippet quality for financial queries |
| Serialised search (Semaphore 1) | DDG rate-limits parallel requests with 403. Sequential + jitter avoids bans |
| asyncio.to_thread for LLM | IronaAI SDK is synchronous; this keeps the async event loop free for DDG fetches |
| Context block prefix | Forces the LLM to use retrieved numbers over potentially stale training data |
| Input normalisation | Handles both `list[str]` and `list[{"input": str}]` formats transparently |

---

## System prompt

The agent uses an expert financial analyst persona with strict output rules:

- Comprehensive answers addressing every sub-question
- Exact figures with units ($M, %, x multiples, bps)
- Calculations show intermediate steps then final answer
- Rankings list all companies ordered
- Retrieved context takes priority over training memory
- Always ends with a direct one-line conclusion

---

## Setup

```bash
pip install ironaai httpx
export IRONA_API_KEY="your_ironlabs_key"
python agent.py test.json > submission.json
```

---

## Files

| File | Purpose |
|---|---|
| `agent.py` | Main agent — run this |
| `test.json` | 23 competition questions |
| `submission.json` | Output — submit this |
| `eval.py` | FABv2 rubric scorer provided by competition |
| `train.json` | 54 labelled training examples |

---

## Evaluation rubric (FABv2)

Scoring checks:
- **Numeric criteria**: does the answer contain the exact number?
- **Qualitative criteria**: do ≥50% of significant words appear in the answer?

Score = fraction of criteria matched across all questions.

---

## What differentiates this submission

1. **Retrieval-augmented** — answers are grounded in live web evidence, not hallucinated from training data
2. **Cost-zero retrieval** — DDG requires no API key or credits
3. **Rate-limit aware** — serialised search with jitter avoids 403s across all 23 questions
4. **Robust input handling** — works with both submission formats the harness may provide
5. **Expert prompt engineering** — system prompt enforces the exact output format the FABv2 rubric checks for
