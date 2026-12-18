"""ViCheck core pipeline: retrieval -> draft -> claim extraction -> verification -> scoring.
Two AI backends (chosen automatically):
  * Gemini API (free tier)  - used when GEMINI_API_KEY is set  -> works anywhere, needed for a live online demo
  * Ollama (Llama 3.2)      - used otherwise                     -> fully offline on your own laptop
"""
import os
import re
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "llama3.2:1b"            # default Ollama model (change with OLLAMA_MODEL in secrets.toml)
LABELS = ("Supported", "Not Mentioned", "Contradicted")

def _load_local_secrets(path=".streamlit/secrets.toml"):
    """Lets you keep GEMINI_API_KEY in .streamlit/secrets.toml (never upload that file to GitHub)."""
    try:
        import tomllib
        with open(path, "rb") as f:
            for k, v in tomllib.load(f).items():
                if isinstance(v, str):
                    os.environ.setdefault(k, v)
    except Exception:
        pass

_load_local_secrets()

def _ollama_model():
    return os.environ.get("OLLAMA_MODEL", MODEL)

def has_gemini_key():
    return bool(os.environ.get("GEMINI_API_KEY"))

def ollama_available():
    """True when the ollama package is installed AND the Ollama app is running on this computer."""
    try:
        import ollama
        ollama.list()
        return True
    except Exception:
        return False

def resolve_backend(backend=None):
    """'gemini' or 'ollama'. Order: explicit argument > VICHECK_BACKEND setting > auto (Gemini if a key exists)."""
    b = (backend or os.environ.get("VICHECK_BACKEND") or "auto").lower()
    if b == "auto":
        return "gemini" if has_gemini_key() else "ollama"
    return b

def backend_name(backend=None):
    return ("Gemini API (online)" if resolve_backend(backend) == "gemini"
            else f"Ollama ({_ollama_model()}, offline)")

def _ask_gemini(prompt):
    if not has_gemini_key():
        raise RuntimeError("No GEMINI_API_KEY found. Add it to .streamlit/secrets.toml (see the guide, Step 6).")
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    last = None
    for wait in (0, 6, 20, 40):                     # retry when the free tier says "too many requests"
        time.sleep(wait)
        try:
            return (client.models.generate_content(model=model, contents=prompt).text or "").strip()
        except Exception as e:
            last = e
            if not any(x in str(e) for x in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                raise
    raise last

def _ask_ollama(prompt, model=None):
    model = model or _ollama_model()
    try:
        import ollama
    except ImportError:
        raise RuntimeError("The 'ollama' Python package is not installed. Run: py -3.12 -m pip install -r requirements-offline.txt")
    try:
        r = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    except Exception as e:
        raise RuntimeError(f"Could not use Ollama ({e}). Open the Ollama app, and make sure you ran: ollama pull {model}") from e
    return r["message"]["content"].strip()

def ask_llm(prompt, model=None, backend=None):
    return _ask_gemini(prompt) if resolve_backend(backend) == "gemini" else _ask_ollama(prompt, model)

class TfidfEmbedder:
    """Light-weight search (no big download). Used automatically when sentence-transformers is not installed.
    Combines whole-word matching with character n-grams, so 'launched' also matches 'launch'."""
    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.words = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(corpus)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(corpus)
    def encode(self, texts):
        from sklearn.preprocessing import normalize
        t = list(texts)
        return np.hstack([normalize(self.words.transform(t)).toarray(),
                          normalize(self.chars.transform(t)).toarray()])

class KnowledgeBase:
    def __init__(self, path="knowledge.txt", embedder=None):
        text = open(path, encoding="utf-8").read()
        self.chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        if embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                embedder = TfidfEmbedder(self.chunks)
        self.embedder = embedder
        self.vectors = np.asarray(embedder.encode(self.chunks))

    def retrieve(self, query, k=3):
        q = np.asarray(self.embedder.encode([query]))
        scores = cosine_similarity(q, self.vectors)[0]
        return [self.chunks[i] for i in scores.argsort()[::-1][:k]]

def generate_draft(query, context, llm=ask_llm):
    return llm("Answer the question using ONLY the context below. If the context does not "
               f"contain the answer, say so.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:")

def extract_claims(draft, llm=ask_llm):
    out = llm("Break the text below into short, single-fact claims. One claim per line. "
              f"No numbering, no extra commentary.\n\nText:\n{draft}")
    claims = [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", c).strip() for c in out.split("\n")]   # strip only leading bullets/numbering
    return [c for c in claims if len(c) > 5]

def verify_claim(claim, context, llm=ask_llm):
    out = llm(f"Context:\n{context}\n\nClaim: {claim}\n\nBased ONLY on the context, is the claim "
              "'Supported', 'Contradicted', or 'Not Mentioned'? Reply with one label only.").lower()
    if "not mentioned" in out or "not_mentioned" in out: return "Not Mentioned"
    if "contradict" in out: return "Contradicted"
    if "support" in out:    return "Supported"
    return "Not Mentioned"          # unclear answer -> treat as unverified (safe default)

def run_pipeline(query, kb, llm=ask_llm, k=3):
    """Returns dict with draft, claims+labels, reliability score and timing."""
    t0 = time.time()
    ctx_chunks = kb.retrieve(query, k=k)
    context = "\n\n".join(ctx_chunks)
    draft = generate_draft(query, context, llm)
    t_draft = time.time() - t0
    results = [(c, verify_claim(c, context, llm)) for c in extract_claims(draft, llm)]
    score = (sum(l == "Supported" for _, l in results) / len(results)) if results else 0.0
    return {"query": query, "context_chunks": ctx_chunks, "draft": draft,
            "results": results, "score": score,
            "seconds_baseline": t_draft, "seconds_total": time.time() - t0}