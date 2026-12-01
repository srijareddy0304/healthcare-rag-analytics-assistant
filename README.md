# Healthcare RAG Analytics Assistant

A reproducible RAG demo for querying **synthetic** healthcare adherence and claims data.

## Features
- Local TF-IDF retrieval works without credentials.
- Optional LangChain + OpenAI embeddings/chat + ChromaDB integration.
- Streamlit interface with retrieved evidence.
- Small benchmark, tests, and GitHub Actions CI.

> All data is synthetic. This is not a clinical decision-support system. Do not use real patient data. Resume claims such as 25% higher answer accuracy or 40% fewer reporting requests require independent, documented evidence; this demo does not establish those outcomes.

## Run locally
Python 3.10+:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
No API key is needed for local mode.

## Optional OpenAI + ChromaDB
```bash
pip install -r requirements-openai.txt
# macOS/Linux
export OPENAI_API_KEY="your-key"
# PowerShell
$env:OPENAI_API_KEY="your-key"
streamlit run app.py
```
Choose **OpenAI + ChromaDB** in the sidebar. API usage may incur charges. Never commit API keys.

## Evaluate
```bash
python -m src.evaluation
pytest -q
```
The benchmark is tiny and synthetic; its retrieval hit rate is not a production accuracy metric.

## Structure
```text
app.py
data/                 # synthetic CSVs
src/                  # data, documents, local and optional OpenAI RAG
evaluation/           # benchmark questions
tests/
.github/workflows/
```

## Safety
Synthetic data only; no PHI. Retrieved records are evidence, not instructions. Outputs may be incomplete and must not guide diagnosis or treatment.
