# """
# Enterprise Agent Core — LangGraph Multi-Step Pipeline
# Works for ANY domain: swap domain_config to change behaviour.
# """

# import os, json, time, logging
# from typing import TypedDict, List
# from langchain_openai import AzureChatOpenAI, ChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.messages import BaseMessage
# from langgraph.graph import StateGraph, END
# from pydantic import BaseModel, Field

# logging.basicConfig(level=logging.INFO)

# DOMAIN_CONFIGS = {
#     "healthcare":       {"name":"Medical Triage Agent",            "system_role":"medical triage specialist",       "escalation_threshold":0.7,  "safety_check":True,  "confidence_floor":0.6},
#     "finance":          {"name":"Financial Analyst Agent",         "system_role":"financial risk analyst",          "escalation_threshold":0.6,  "safety_check":True,  "confidence_floor":0.65},
#     "customer_support": {"name":"Support Resolution Agent",        "system_role":"customer support specialist",     "escalation_threshold":0.5,  "safety_check":False, "confidence_floor":0.5},
#     "itsm":             {"name":"Change Risk Intelligence Agent",  "system_role":"SRE change management analyst",   "escalation_threshold":0.75, "safety_check":True,  "confidence_floor":0.7},
# }

# class AgentState(TypedDict):
#     query: str; domain: str; intent: str; risk_level: str
#     retrieved_docs: List[dict]; tool_results: List[dict]
#     reasoning: str; final_answer: str; confidence_score: float
#     escalate: bool; citations: List[str]; safety_flags: List[str]
#     messages: List[BaseMessage]; latency_ms: int

# class IntentClassification(BaseModel):
#     intent: str; risk_level: str
#     confidence: float = Field(ge=0.0, le=1.0)
#     requires_escalation: bool

# class StructuredAnswer(BaseModel):
#     summary: str
#     key_points: List[str] = Field(description="3-5 actionable bullet points")
#     citations: List[str]
#     confidence_score: float = Field(ge=0.0, le=1.0)
#     escalate: bool
#     reasoning_chain: str
#     safety_flags: List[str] = Field(default=[])

# def get_llm(structured=None):
#     if os.getenv("AZURE_OPENAI_ENDPOINT"):
#         llm = AzureChatOpenAI(
#             azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
#             api_key=os.environ["AZURE_OPENAI_KEY"],
#             api_version=os.getenv("AZURE_API_VERSION","2024-02-01"),
#             deployment_name=os.getenv("AZURE_DEPLOYMENT","gpt-4"),
#             temperature=0.2, max_tokens=2000)
#     else:
#         llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"], temperature=0.2, max_tokens=2000)
#     return llm.with_structured_output(structured) if structured else llm

# def classify_intent(state):
#     cfg = DOMAIN_CONFIGS.get(state["domain"], DOMAIN_CONFIGS["customer_support"])
#     llm = get_llm(IntentClassification)
#     prompt = ChatPromptTemplate.from_messages([
#         ("system", f"You are a {cfg['system_role']}. Classify intent and risk. Escalate if confidence < {cfg['escalation_threshold']} or HIGH risk."),
#         ("human", "Query: {query}")])
#     r = (prompt | llm).invoke({"query": state["query"]})
#     return {**state, "intent":r.intent, "risk_level":r.risk_level, "confidence_score":r.confidence, "escalate":r.requires_escalation}

# def retrieve_knowledge(state):
#     # Stub — replace with: VectorRetriever(domain=state["domain"]).search(state["query"], k=5)
#     docs = [{"id":f"DOC-{i+1:03}","content":f"Context for '{state['intent']}' — chunk {i+1}.","source":f"kb/{state['domain']}_policy_{i+1}.pdf","score":round(0.95-i*0.07,2)} for i in range(3)]
#     return {**state, "retrieved_docs": docs}

# def run_tools(state):
#     # Stub — replace with domain tools: drug_interaction_checker, calc_tool, risk_scorer etc.
#     results = [{"tool":"confidence_scorer","result":state["confidence_score"],"status":"ok"},
#                {"tool":"risk_assessor","result":state["risk_level"],"status":"ok"}]
#     return {**state, "tool_results": results}

# def generate_answer(state):
#     cfg = DOMAIN_CONFIGS.get(state["domain"], DOMAIN_CONFIGS["customer_support"])
#     llm = get_llm(StructuredAnswer)
#     context = "\n".join([f"[{d['id']}] score={d['score']}: {d['content']}" for d in state["retrieved_docs"]])
#     prompt = ChatPromptTemplate.from_messages([
#         ("system", f"You are an expert {cfg['system_role']}. Answer ONLY from context. Cite doc IDs. Safety check: {cfg['safety_check']}"),
#         ("human", "Query: {query}\nIntent: {intent}\nRisk: {risk_level}\n\nContext:\n{context}\n\nTools: {tools}")])
#     r = (prompt | llm).invoke({"query":state["query"],"intent":state["intent"],"risk_level":state["risk_level"],"context":context,"tools":json.dumps(state["tool_results"])})
#     answer = f"**Summary**: {r.summary}\n\n**Key Points**:\n" + "\n".join(f"• {p}" for p in r.key_points)
#     answer += f"\n\n**Reasoning**: {r.reasoning_chain}\n**Citations**: {', '.join(r.citations) or 'None'}"
#     answer += f"\n**Confidence**: {r.confidence_score:.0%} | {'⚠️ ESCALATE' if r.escalate else '✅ Resolved'}"
#     return {**state, "final_answer":answer, "citations":r.citations, "confidence_score":r.confidence_score, "escalate":r.escalate, "reasoning":r.reasoning_chain, "safety_flags":r.safety_flags}

# def safety_check(state):
#     flags = list(state.get("safety_flags", []))
#     cfg = DOMAIN_CONFIGS.get(state["domain"], {})
#     if state["risk_level"]=="HIGH" and not state["escalate"]:
#         flags.append("High risk resolved without escalation — review recommended")
#     if state["confidence_score"] < cfg.get("confidence_floor", 0.5):
#         flags.append(f"Low confidence ({state['confidence_score']:.0%}) — output may be unreliable")
#     return {**state, "safety_flags": flags}

# def build_agent(domain="customer_support"):
#     g = StateGraph(AgentState)
#     g.add_node("classify",  classify_intent)
#     g.add_node("retrieve",  retrieve_knowledge)
#     g.add_node("tools",     run_tools)
#     g.add_node("answer",    generate_answer)
#     g.add_node("safety",    safety_check)
#     g.set_entry_point("classify")
#     g.add_edge("classify","retrieve"); g.add_edge("retrieve","tools")
#     g.add_edge("tools","answer"); g.add_edge("answer","safety"); g.add_edge("safety",END)
#     return g.compile()

# def run_agent(query: str, domain: str = "customer_support") -> AgentState:
#     agent = build_agent(domain)
#     state: AgentState = {"query":query,"domain":domain,"intent":"","risk_level":"","retrieved_docs":[],"tool_results":[],"reasoning":"","final_answer":"","confidence_score":0.0,"escalate":False,"citations":[],"safety_flags":[],"messages":[],"latency_ms":0}
#     t = time.time()
#     result = agent.invoke(state)
#     result["latency_ms"] = round((time.time()-t)*1000)
#     return result

# if __name__ == "__main__":
#     import sys
#     domain = sys.argv[1] if len(sys.argv)>1 else "healthcare"
#     query  = sys.argv[2] if len(sys.argv)>2 else "What are the triage steps for chest pain?"
#     out = run_agent(query, domain)
#     print(out["final_answer"])
#     print(f"\nLatency: {out['latency_ms']}ms | Confidence: {out['confidence_score']:.0%} | Escalate: {out['escalate']}")
"""
Finance Competition Agent
- Uses IronaAI SDK (fixes the 404 dead endpoint)
- Fetches real data: SEC EDGAR full-text search + Yahoo Finance prices
- Stuffs context into prompt before calling the model
- Model: openai/gpt-4o-mini via IronaAI (confirmed working from pythontest.py)
"""

import asyncio
import os
import re
import json
import urllib.request
import urllib.parse
from datetime import datetime, timedelta

MODEL = "qwen/qwen3.5-9b"
MAX_STEPS = 1
CONCURRENT_REQUESTS = 3  # conservative to avoid rate limits
DEPENDENCIES = ["ironaai"]

SYSTEM_PROMPT = """You are an expert financial analyst and investment banker with deep expertise in SEC filings, financial modeling, equity research, and capital markets.

You will be given RETRIEVED FINANCIAL CONTEXT (from SEC EDGAR and market data) followed by the question. Use the context to answer with precise numbers.

STRICT RULES:
- Use exact figures from the context. If context has the number, use it verbatim.
- Always include units: $M, $B, $K, %, x multiples, bps.
- For calculations: show the formula, intermediate steps, then the final answer.
- For multi-part questions: number each part (i), (ii), (iii) and answer each explicitly.
- For comparisons/rankings: list all companies ranked from highest to lowest.
- For percentage changes: show both values and the delta.
- For basis points: 1% = 100 bps, state the direction (increase/decrease).
- End every answer with a direct one-line conclusion.
- If context doesn't contain a needed number, state what's missing then give your best estimate from financial knowledge, clearly labeled as "Estimate:".
- Never say "I don't have access" — always attempt an answer."""


# ── Synchronous helpers (no aiohttp dependency needed) ──────────────────────

def _http_get(url: str, headers: dict = None, timeout: int = 10) -> str:
    """Simple urllib GET, returns text or empty string on error."""
    try:
        req = urllib.request.Request(url, headers=headers or {})
        req.add_header("User-Agent", "financial-research-agent/1.0 (research@example.com)")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def extract_tickers(question: str) -> list[str]:
    """Extract NYSE/NASDAQ tickers from question text."""
    # Pattern: NYSE: TICKER or NASDAQ: TICKER
    exchange_tickers = re.findall(r'(?:NYSE|NASDAQ):\s*([A-Z]{1,5})', question)
    # Also catch bare tickers in parentheses like (WDAY) or $AAPL
    paren_tickers = re.findall(r'\(([A-Z]{2,5})\)', question)
    # Combine, deduplicate, keep order
    seen = set()
    result = []
    for t in exchange_tickers + paren_tickers:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result[:4]  # max 4 tickers


def extract_dates(question: str) -> list[str]:
    """Extract date strings from question."""
    # Formats: MM/DD/YY, MM/DD/YYYY, Month DD YYYY, FY2024, Q1 2024
    dates = re.findall(r'\d{1,2}/\d{1,2}/\d{2,4}', question)
    fy = re.findall(r'FY\s*20\d{2}', question)
    return dates + fy


def fetch_sec_edgar(ticker: str, question: str) -> str:
    """
    Search SEC EDGAR full-text search for recent filings.
    Returns up to 2000 chars of relevant filing metadata/excerpts.
    """
    # Determine filing type hint from question
    filing_types = "10-K,10-Q,8-K"
    if any(w in question.lower() for w in ['acquisition', 'merger', 'announce']):
        filing_types = "8-K,SC 13D,DEFM14A"
    elif any(w in question.lower() for w in ['annual', 'fy2024', 'fy2023', 'fy2022']):
        filing_types = "10-K"
    elif any(w in question.lower() for w in ['quarter', 'q1', 'q2', 'q3', 'q4']):
        filing_types = "10-Q"

    # Step 1: Get CIK for ticker
    cik_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&forms={filing_types}"
    
    # Use EDGAR company search
    company_url = f"https://www.sec.gov/cgi-bin/browse-edgar?company=&CIK={ticker}&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany&output=atom"
    company_data = _http_get(company_url)
    
    # EDGAR full text search (most useful)
    search_url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"q={urllib.parse.quote(ticker)}"
        f"&dateRange=custom&startdt=2023-01-01"
        f"&forms={urllib.parse.quote(filing_types)}"
    )
    search_data = _http_get(search_url)
    
    # Try the newer EDGAR search API
    api_url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"q=%22{ticker}%22&forms={filing_types}&dateRange=custom&startdt=2023-01-01&enddt=2026-12-31"
    )
    api_data = _http_get(api_url)

    # Also try to get recent filings list via submissions API
    submissions_url = f"https://data.sec.gov/submissions/CIK{ticker.zfill(10)}.json"
    # We don't know the CIK, so use the company facts endpoint differently
    # Use EDGAR company search instead
    company_facts_search = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&forms=10-K&dateRange=custom&startdt=2024-01-01"
    facts_data = _http_get(company_facts_search)

    # Combine and truncate
    combined = (api_data[:800] + "\n" + facts_data[:600] + "\n" + company_data[:400]).strip()
    if not combined or len(combined) < 50:
        return f"[SEC EDGAR: Limited data retrieved for {ticker}]"
    return f"[SEC EDGAR - {ticker} ({filing_types})]:\n{combined[:2000]}"


def fetch_yahoo_price(ticker: str, question: str) -> str:
    """
    Fetch historical prices from Yahoo Finance (no API key needed).
    Returns key price points relevant to the question.
    """
    # Yahoo Finance chart API
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=3y"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    
    raw = _http_get(url, headers=headers, timeout=12)
    if not raw:
        return f"[Yahoo Finance: No price data for {ticker}]"
    
    try:
        data = json.loads(raw)
        result = data.get("chart", {}).get("result", [])
        if not result:
            return f"[Yahoo Finance: Empty response for {ticker}]"
        
        chart = result[0]
        meta = chart.get("meta", {})
        timestamps = chart.get("timestamp", [])
        quotes = chart.get("indicators", {}).get("quote", [{}])[0]
        closes = quotes.get("close", [])
        
        if not timestamps or not closes:
            return f"[Yahoo Finance: No price history for {ticker}]"
        
        # Build date->price map
        price_map = {}
        for ts, close in zip(timestamps, closes):
            if close is not None:
                dt = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
                price_map[dt] = round(close, 2)
        
        # Extract dates mentioned in question
        mentioned_dates = extract_dates(question)
        
        # Always include: most recent, 1yr ago, 2yr ago, and any mentioned dates
        sorted_dates = sorted(price_map.keys())
        key_dates = []
        if sorted_dates:
            key_dates.append(sorted_dates[-1])   # most recent
            # Find dates near mentioned dates
            for md in mentioned_dates:
                try:
                    # Normalize date format
                    parts = md.replace("/","-").split("-")
                    if len(parts) == 3:
                        if len(parts[2]) == 2:
                            parts[2] = "20" + parts[2]
                        target = f"{parts[2]}-{parts[0].zfill(2)}-{parts[1].zfill(2)}"
                        # Find nearest trading day
                        for offset in range(5):
                            candidate = (datetime.strptime(target, "%Y-%m-%d") + timedelta(days=offset)).strftime("%Y-%m-%d")
                            if candidate in price_map:
                                key_dates.append(candidate)
                                break
                            candidate = (datetime.strptime(target, "%Y-%m-%d") - timedelta(days=offset)).strftime("%Y-%m-%d")
                            if candidate in price_map:
                                key_dates.append(candidate)
                                break
                except Exception:
                    pass
        
        # Add some anchor points
        for anchor in ["2025-12-31", "2024-12-31", "2023-12-31", "2025-03-31", "2024-03-31"]:
            for offset in range(5):
                try:
                    candidate = (datetime.strptime(anchor, "%Y-%m-%d") + timedelta(days=offset)).strftime("%Y-%m-%d")
                    if candidate in price_map:
                        key_dates.append(candidate)
                        break
                    candidate = (datetime.strptime(anchor, "%Y-%m-%d") - timedelta(days=offset)).strftime("%Y-%m-%d")
                    if candidate in price_map:
                        key_dates.append(candidate)
                        break
                except Exception:
                    pass
        
        # Deduplicate and build output
        seen = set()
        lines = [f"{ticker} - Current price: ${meta.get('regularMarketPrice', 'N/A')} | 52w High: ${meta.get('fiftyTwoWeekHigh', 'N/A')} | 52w Low: ${meta.get('fiftyTwoWeekLow', 'N/A')}"]
        for dt in sorted(set(key_dates)):
            if dt in price_map and dt not in seen:
                seen.add(dt)
                lines.append(f"  {dt}: ${price_map[dt]}")
        
        return f"[Yahoo Finance - {ticker}]:\n" + "\n".join(lines)
    
    except Exception as e:
        return f"[Yahoo Finance: Parse error for {ticker}: {e}]"


def fetch_context(question: str) -> str:
    """
    Main context fetcher. Detects what data is needed and fetches it.
    Returns a context string to prepend to the prompt.
    """
    tickers = extract_tickers(question)
    if not tickers:
        return ""
    
    needs_prices = any(w in question.lower() for w in [
        'share price', 'stock price', 'closing', 'return', 'premium',
        'market cap', 'ev/', 'enterprise value', 'lbo', 'offer price',
        'price performance', 'ytd', 'trading at'
    ])
    
    needs_filings = any(w in question.lower() for w in [
        'sec', 'filing', '10-k', '10-q', '8-k', 'annual', 'quarterly',
        'revenue', 'ebitda', 'gross margin', 'eps', 'earnings', 'guidance',
        'balance sheet', 'income statement', 'cash flow', 'debt', 'equity',
        'acquisition', 'merger', 'dividend', 'capex', 'cfo', 'ceo', 'board'
    ])
    
    # Always fetch filings for financial questions
    needs_filings = needs_filings or len(tickers) > 0
    
    context_parts = []
    
    for ticker in tickers:
        if needs_filings:
            sec_data = fetch_sec_edgar(ticker, question)
            if sec_data:
                context_parts.append(sec_data)
        
        if needs_prices:
            price_data = fetch_yahoo_price(ticker, question)
            if price_data:
                context_parts.append(price_data)
    
    if not context_parts:
        return ""
    
    header = "=== RETRIEVED FINANCIAL CONTEXT ===\n"
    footer = "\n=== END CONTEXT ===\n\nUsing the above context and your financial expertise, answer:\n"
    return header + "\n\n".join(context_parts) + footer


# ── Main agent logic ─────────────────────────────────────────────────────────

def run_batch_sync(inputs: list[str], api_key: str) -> list[str]:
    """Synchronous batch runner using IronaAI SDK."""
    if not api_key:
        return ["unknown"] * len(inputs)

    from ironaai import IronaAI
    client = IronaAI(api_key=api_key)

    results = []
    for i, inp in enumerate(inputs):
        print(f"  [{i+1}/{len(inputs)}] Processing: {inp[:60]}...", flush=True)
        try:
            # Fetch real financial context
            context = fetch_context(inp)
            
            # Build augmented user message
            if context:
                user_content = context + inp
            else:
                user_content = inp
            
            response = client.completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                model=MODEL,
            )
            answer = response.choices[0].message.content or ""
            results.append(answer.strip())
            print(f"    ✓ Done ({len(answer)} chars)", flush=True)

        except Exception as e:
            print(f"    ✗ Error: {e}", flush=True)
            # Fallback: call without context
            try:
                response = client.completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": inp},
                    ],
                    model=MODEL,
                )
                answer = response.choices[0].message.content or ""
                results.append(answer.strip())
            except Exception as e2:
                results.append(f"Error: {e2}")

    return results


async def run_batch(inputs: list[str], api_key: str) -> list[str]:
    """
    Async wrapper required by competition harness.
    Runs the synchronous IronaAI client in a thread pool.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, run_batch_sync, inputs, api_key)


if __name__ == "__main__":
    import sys

    inputs_file = sys.argv[1]
    with open(inputs_file) as f:
        raw = json.load(f)

    # Handle both formats: [{"input": "..."}, ...] and ["...", ...]
    if raw and isinstance(raw[0], dict):
        inputs = [item["input"] for item in raw]
    else:
        inputs = raw

    # Try both env var names
    api_key = (
        os.environ.get("IRONAAI_API_KEY") or
        os.environ.get("IronLabs_API_KEY") or
        ""
    )

    print(f"Running {len(inputs)} questions with model {MODEL}...", flush=True)
    predictions = asyncio.run(run_batch(inputs, api_key))
    print(json.dumps(predictions))