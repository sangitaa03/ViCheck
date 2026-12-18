# ViCheck - Self-Auditing RAG Agent (web application)

I built ViCheck as a web app that answers a question from a document, splits the answer into single claims, and checks every claim against the source. Each claim is labelled Supported, Not in document, or Contradicted.

## Two AI modes
| Mode | Needs | Where it works |
|---|---|---|
| Online - Google Gemini (free tier) | internet + free API key | my laptop and the live link |
| Offline - Ollama (Llama 3.2) | Ollama installed, no internet | my laptop only |

If both are ready, I can switch between them using the sidebar "AI mode" option. I can also force one with `VICHECK_BACKEND = "gemini"` or `"ollama"`.

## Run on my laptop
1. Get a key: aistudio.google.com/apikey
2. Create `.streamlit/secrets.toml` with:  GEMINI_API_KEY = "your-key"
   (optional login: APP_USERNAME, APP_PASSWORD, APP_HINT; optional small model: OLLAMA_MODEL = "llama3.2:1b")
3. py -3.12 -m pip install -r requirements.txt
4. Offline mode only: install Ollama (ollama.com), `ollama pull llama3.2`, then
   py -3.12 -m pip install -r requirements-offline.txt
5. py -3.12 -m streamlit run app.py

## Live demo (Streamlit Community Cloud)
I upload these files to a public GitHub repo (never upload `.streamlit/secrets.toml`), then on share.streamlit.io:
New app -> select my repo -> main file app.py -> Advanced settings -> Secrets -> paste my secrets lines -> Deploy.

## Evaluation (numbers for my report)
py -3.12 evaluate.py run  ->  fill human_label in results.csv  ->  py -3.12 evaluate.py score