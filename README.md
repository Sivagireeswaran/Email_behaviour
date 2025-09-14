Email Behavior Orchestrator (Streamlit + CrewAI)
================================================

AI suggests; human approves or overrides. This app reads email threads, detects behaviors (Confirmation, Objection, Escalation, New Information, Uncategorized), proposes actions via configurable rules, and lets a human confirm or override with one click. Results persist to JSON.

Requirements
- Python 3.11+
- OpenAI or Perplexity API key or Grok API key (optional at dev time; app falls back to heuristics if LLMs unavailable)

Setup
1. Create and activate a virtual environment.
2. Install dependencies.
3. Set environment variables.

Windows PowerShell (OpenAI):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
$env:OPENAI_API_KEY = "sk-..."  # required for CrewAI to use OpenAI
$env:OPENAI_MODEL_NAME = "gpt-4o-mini"  # optional, default used if unset
```

Windows PowerShell (Perplexity):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
$env:PPLX_API_KEY = "pplx-..."  # Perplexity API key
# Optional: override model
$env:MODEL_NAME = "perplexity/llama-3.1-sonar-small-128k-chat"
```

Run the app
```
streamlit run app.py
```

Project structure
- `app.py`: Streamlit frontend
- `utils/agents.py`: CrewAI 2-agent pipeline (analyzer + reviewer) with heuristic fallback
- `utils/storage.py`: JSON I/O for threads, rules, and results
- `data/threads.sample.json`: sample threads
- `data/rules.defaults.json`: default behavior→action mapping
- `storage/`: persisted results and custom rules
- `.streamlit/config.toml`: theme

How it works
- Analyze any thread to run the agents and get summary + behaviors.
- Suggested actions are mapped from behaviors using editable rules (left sidebar).
- Approve to accept the suggestion as-is; Override to save a custom action string.
- All saves go to `storage/results.json` with timestamps.

Notes
- If `crewai` or `openai` is not installed or the key is missing, the app uses a heuristic fallback so you can still demo the flow.
- To customize starting data, edit files in `data/`.

