"""
Finance AI Agent — IronLabs Hackathon
Usage:  python agent.py test.json > submission.json
        python agent.py test.json submission.json
Requires: pip install httpx
"""

import asyncio
import json
import os
import random
import re
import sys
import time

import httpx

# ── Azure OpenAI Configuration ────────────────────────────────────────────────
AZURE_OPENAI_KEY  = 
AZURE_ENDPOINT    =  # no trailing slash
API_VERSION       = 
DEPLOYMENT_NAME   =    # e.g. gpt-4o, gpt-35-turbo

CONCURRENT_REQUESTS = 3                       # parallel LLM calls
DDG_SEMAPHORE       = asyncio.Semaphore(1)    # serialise DDG to avoid 403s
DDG_MIN_DELAY       = 1.0                     # seconds between DDG calls
DDG_MAX_DELAY       = 2.5

SYSTEM_PROMPT = """You are a senior financial analyst with deep expertise in public company filings, M&A transactions, equity research, and quantitative finance.

STRICT OUTPUT RULES:
1. Answer EVERY sub-question in the prompt completely.
2. Use exact figures with units ($M, %, x multiples, bps, thousands, millions, billions).
3. For calculations, show all intermediate steps clearly, then state the final answer.
4. For rankings, list ALL companies in order from highest to lowest (or as requested).
5. If RETRIEVED CONTEXT is provided, prioritise those numbers over your training memory.
6. Never fabricate data. If a specific number is unavailable, say so explicitly and explain why.
7. End every response with a one-line direct conclusion summarising the key finding.

Format numbers consistently: use commas for thousands (e.g. $1,234.5M), percentages to 1-2 decimal places, multiples to 1-2 decimal places."""


# ── DuckDuckGo retrieval ──────────────────────────────────────────────────────

def _build_search_query(question: str) -> str:
    """Extract tickers, years, KPIs → focused search string."""
    tickers = re.findall(r'\b[A-Z]{2,5}\b', question)
    years   = re.findall(r'\b(20\d{2}|FY\s*\d{2,4}|Q[1-4]\s*\d{4})\b', question)
    kw_map  = {
        'revenue':    'revenue',
        'gross margin': 'gross margin',
        'ebitda':     'EBITDA',
        'capex':      'capital expenditure',
        'eps':        'earnings per share',
        'dividend':   'dividend payout',
        'retention':  'retention rate',
        'inventory':  'inventory turnover',
        'acquisition':'acquisition deal',
        'merger':     'merger',
        'synerg':     'synergies',
        'loyalty':    'loyalty program',
        'guidance':   'guidance',
        'beat':       'earnings beat',
        'miss':       'earnings miss',
    }
    kws = [v for k, v in kw_map.items() if k in question.lower()]

    STOPWORDS = {
        'FOR', 'AND', 'THE', 'USE', 'ITS', 'FY', 'KPI', 'RAG',
        'DDG', 'LLM', 'EV', 'EPS', 'USD', 'CEO', 'SEC', 'IPO',
        'YOY', 'CAGR', 'SGA', 'USA', 'NYSE', 'NASDAQ',
        'Q1', 'Q2', 'Q3', 'Q4', 'BY', 'OR', 'OF', 'IN',
    }
    parts  = [t for t in tickers if t not in STOPWORDS]
    parts += years[:2]
    parts += kws[:3]
    query  = ' '.join(dict.fromkeys(parts))
    if not query.strip():
        query = question[:80]
    return query + ' financial results'


async def _ddg_instant(query: str, http: httpx.AsyncClient) -> str:
    """DuckDuckGo Instant Answer API."""
    try:
        r = await http.get(
            'https://api.duckduckgo.com/',
            params={'q': query, 'format': 'json', 'no_html': '1', 'skip_disambig': '1'},
            timeout=10,
        )
        if r.status_code == 200:
            data  = r.json()
            parts = []
            if data.get('AbstractText'):
                parts.append(data['AbstractText'])
            for topic in data.get('RelatedTopics', [])[:4]:
                if isinstance(topic, dict) and topic.get('Text'):
                    parts.append(topic['Text'])
            return '\n'.join(parts)
    except Exception:
        pass
    return ''


async def _ddg_html(query: str, http: httpx.AsyncClient) -> str:
    """DuckDuckGo HTML search scrape — richer fallback."""
    try:
        r = await http.get(
            'https://html.duckduckgo.com/html/',
            params={'q': query},
            headers={'User-Agent': 'Mozilla/5.0 (compatible; FinBot/1.0)'},
            timeout=12,
        )
        if r.status_code == 200:
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
            clean    = [re.sub(r'<[^>]+>', '', s).strip() for s in snippets[:6]]
            return '\n'.join(clean)
    except Exception:
        pass
    return ''


async def _ddg_fetch(question: str, http: httpx.AsyncClient) -> str:
    """Rate-limited DDG fetch with instant-answer → HTML fallback."""
    query = _build_search_query(question)
    async with DDG_SEMAPHORE:
        await asyncio.sleep(random.uniform(DDG_MIN_DELAY, DDG_MAX_DELAY))
        ctx = await _ddg_instant(query, http)
        if not ctx:
            await asyncio.sleep(random.uniform(0.5, 1.0))
            ctx = await _ddg_html(query, http)

    if ctx:
        return (
            f"=== RETRIEVED CONTEXT (search: {query[:120]}) ===\n"
            f"{ctx[:2000]}\n"
            "=== END CONTEXT ===\n\n"
        )
    return ''


# ── LLM call via Azure OpenAI ─────────────────────────────────────────────────

async def run_batch(inputs: list) -> list:
    """Run all questions concurrently with DDG RAG + Azure OpenAI LLM."""
    if not AZURE_OPENAI_KEY or AZURE_OPENAI_KEY == "your_azure_openai_key":
        print("ERROR: AZURE_OPENAI_KEY is not configured.", file=sys.stderr)
        return ["unknown"] * len(inputs)

    llm_sem = asyncio.Semaphore(CONCURRENT_REQUESTS)

    # Build the Azure OpenAI endpoint URL once
    azure_url = (
        f"{AZURE_ENDPOINT.rstrip('/')}"
        f"/openai/deployments/{DEPLOYMENT_NAME}"
        f"/chat/completions"
    )

    async def _call(idx: int, inp: str):
        # 1. Retrieve context from DuckDuckGo
        async with httpx.AsyncClient(follow_redirects=True) as http:
            context = await _ddg_fetch(inp, http)

        user_msg = (context + inp) if context else inp
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ]

        # 2. Call Azure OpenAI
        try:
            async with llm_sem:
                async with httpx.AsyncClient() as client:
                    r = await client.post(
                        azure_url,
                        headers={
                            "api-key":       AZURE_OPENAI_KEY,
                            "Content-Type":  "application/json",
                        },
                        params={"api-version": API_VERSION},
                        json={"messages": msgs},
                        timeout=120,
                    )

            response_data = r.json()

            # Surface API-level errors clearly
            if "error" in response_data:
                err = response_data["error"]
                print(
                    f"[Q{idx+1}] Azure API error {err.get('code')}: {err.get('message')}",
                    file=sys.stderr,
                )
                return idx, "unknown"

            answer = response_data["choices"][0]["message"]["content"]

        except Exception as e:
            print(f"[Q{idx+1}] LLM error: {e}", file=sys.stderr)
            answer = "unknown"

        print(f"  [Q{idx+1}/{len(inputs)}] done", file=sys.stderr)
        return idx, answer

    tasks   = [_call(i, inp) for i, inp in enumerate(inputs)]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: x[0])
    return [ans for _, ans in results]


# ── Input normalisation ───────────────────────────────────────────────────────

def load_inputs(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)
    out = []
    for item in raw:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            out.append(item.get('input') or item.get('question') or str(item))
        else:
            out.append(str(item))
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    if len(sys.argv) < 2:
        print("Usage: python agent.py test.json [output.json]", file=sys.stderr)
        sys.exit(1)

    input_path  = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) >= 3 else None

    inputs = load_inputs(input_path)
    print(f"Loaded {len(inputs)} questions from {input_path}", file=sys.stderr)

    t0      = time.time()
    answers = await run_batch(inputs)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s", file=sys.stderr)

    output = json.dumps(answers, indent=2, ensure_ascii=False)

    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f"Saved to {output_path}", file=sys.stderr)
    else:
        print(output)


if __name__ == '__main__':
    asyncio.run(main())