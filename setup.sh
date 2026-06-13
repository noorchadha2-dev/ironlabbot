#!/bin/bash
echo "Setting up hackathon environment..."
pip install -r requirements.txt -q
echo ""
echo "Set your API key:"
echo "  export OPENAI_API_KEY=sk-..."
echo "  # OR for Azure:"
echo "  export AZURE_OPENAI_ENDPOINT=https://..."
echo "  export AZURE_OPENAI_KEY=..."
echo ""
echo "Run agent:     python agent/core_agent.py healthcare"
echo "Run eval:      python eval/harness.py --domain healthcare --samples 5"
echo "Run dashboard: streamlit run ui/dashboard.py"
