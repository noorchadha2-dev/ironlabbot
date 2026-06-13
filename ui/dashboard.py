"""
Streamlit Demo Dashboard — Enterprise Agent + Live Eval Metrics
Run: streamlit run ui/dashboard.py
This is your demo UI for judges. Clean, functional, shows metrics prominently.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(
    page_title="Enterprise AI Agent — IronLabs",
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded"
)

DOMAIN_META = {
    "healthcare":       {"icon":"🏥","label":"Healthcare Triage",     "placeholder":"Patient presents with sudden severe headache, BP 190/110, photophobia..."},
    "finance":          {"icon":"💰","label":"Financial Risk",         "placeholder":"Transaction: ₹47,500 cash deposit, same customer made ₹46,200 deposit yesterday..."},
    "customer_support": {"icon":"🎧","label":"Customer Support",       "placeholder":"My order hasn't arrived after 12 days and tracking shows stuck at warehouse..."},
    "itsm":             {"icon":"⚙️","label":"ITSM / Change Risk",     "placeholder":"CHG0047821: DB schema migration on prod payment service, scheduled Friday 2pm..."},
}

# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")
    domain = st.selectbox("Domain", list(DOMAIN_META.keys()),
                          format_func=lambda x: f"{DOMAIN_META[x]['icon']} {DOMAIN_META[x]['label']}")
    st.divider()
    st.subheader("Agent Pipeline")
    st.markdown("""
- ✅ Intent Classification
- ✅ Knowledge Retrieval (RAG)
- ✅ Tool Calling
- ✅ Structured Answer Generation
- ✅ Safety Validation
- ✅ Confidence Scoring
""")
    st.divider()
    st.caption("Built by Noor Chadha | IronLabs 2025")

# Main header
st.title(f"{DOMAIN_META[domain]['icon']} Enterprise AI Agent")
st.caption(f"Domain: **{DOMAIN_META[domain]['label']}** | Production-grade: retrieval + tools + eval harness + confidence scoring")

# Query input
query = st.text_area(
    "Enter your query",
    height=110,
    placeholder=DOMAIN_META[domain]["placeholder"]
)

col_run, col_clear = st.columns([1, 5])
with col_run:
    run_btn = st.button("🚀 Run Agent", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear", use_container_width=False):
        st.session_state.pop("last_result", None)
        st.rerun()

# Agent output
if run_btn and query:
    with st.spinner("Running 5-step agent pipeline..."):
        try:
            from agent.core_agent import run_agent
            result = run_agent(query, domain)
            st.session_state.last_result = result

        except Exception as e:
            st.error(f"Error: {e}\n\nMake sure OPENAI_API_KEY is set: `export OPENAI_API_KEY=sk-...`")

if "last_result" in st.session_state:
    r = st.session_state.last_result
    st.divider()

    # Metrics row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Confidence",  f"{r.get('confidence_score', 0):.0%}")
    m2.metric("Latency",     f"{r.get('latency_ms', 0)}ms")
    m3.metric("Risk Level",  r.get("risk_level", "N/A"))
    m4.metric("Citations",   len(r.get("citations", [])))
    m5.metric("Escalate",    "⚠️ YES" if r.get("escalate") else "✅ NO",
              delta="Human review needed" if r.get("escalate") else "Auto-resolved",
              delta_color="inverse" if r.get("escalate") else "normal")

    if r.get("safety_flags"):
        st.warning("⚠️ Safety flags detected:\n" + "\n".join(f"• {f}" for f in r["safety_flags"]))

    st.subheader("📋 Agent Response")
    st.markdown(r["final_answer"])

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander("🔍 Pipeline Trace"):
            st.json({
                "intent":       r.get("intent"),
                "risk_level":   r.get("risk_level"),
                "reasoning":    r.get("reasoning"),
                "citations":    r.get("citations"),
                "tool_results": r.get("tool_results"),
                "safety_flags": r.get("safety_flags"),
            })
    with col_b:
        with st.expander("📄 Retrieved Documents"):
            for d in r.get("retrieved_docs", []):
                st.write(f"**{d['id']}** (relevance={d['score']}): {d['content']}")

# Evaluation harness section
st.divider()
st.subheader("🧪 Evaluation Harness")
st.caption("Run the full benchmark — this is what separates a system from a chatbot.")

e1, e2, e3 = st.columns([2, 1, 1])
with e1:
    eval_domain  = st.selectbox("Eval Domain", list(DOMAIN_META.keys()),
                                format_func=lambda x: f"{DOMAIN_META[x]['icon']} {DOMAIN_META[x]['label']}", key="eval_d")
with e2:
    eval_samples = st.slider("Samples", 1, 5, 3)
with e3:
    eval_btn = st.button("▶️ Run Evaluation", type="secondary", use_container_width=True)

if eval_btn:
    with st.spinner(f"Running {eval_samples} samples through {eval_domain} benchmark..."):
        try:
            from eval.harness import run_evaluation
            summary = run_evaluation(eval_domain, eval_samples)

            r1,r2,r3,r4,r5 = st.columns(5)
            r1.metric("Accuracy",          f"{summary.accuracy:.0%}")
            r2.metric("Groundedness",      f"{summary.groundedness:.0%}")
            r3.metric("Hallucination Rate",f"{summary.hallucination_rate:.0%}")
            r4.metric("Tool Success",      f"{summary.tool_success_rate:.0%}")
            r5.metric("Avg Latency",       f"{summary.avg_latency_ms}ms")

            # Per-question breakdown table
            import pandas as pd
            rows = [{
                "ID":          r.question_id,
                "Question":    r.question[:55] + "...",
                "Correctness": f"{r.correctness:.2f}",
                "Groundedness":f"{r.groundedness:.2f}",
                "Confidence":  f"{r.confidence:.0%}",
                "Hallucinated":r.hallucinated,
                "Escalated":   r.escalated,
                "Latency":     f"{r.latency_ms}ms",
            } for r in summary.results]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        except Exception as e:
            st.error(f"Eval error: {e}")
