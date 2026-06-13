# Enterprise Agent Hackathon Starter Kit
**By Noor Chadha | AIOPS / LLM Engineer**

> Drop this into any domain. Win Track 1.

## Structure
```
hackathon-kit/
├── agent/          # Core agent loop (LangGraph)
├── eval/           # Evaluation harness (precision, recall, groundedness)
├── prompts/        # Domain-swappable system prompts
├── tools/          # Reusable tools (search, classify, validate)
├── domains/        # Domain configs (healthcare, finance, support)
└── ui/             # Minimal Streamlit dashboard
```

## Quickstart
```bash
pip install langchain langchain-openai langgraph pydantic streamlit faiss-cpu
export OPENAI_API_KEY=...
python agent/run.py --domain healthcare
```
