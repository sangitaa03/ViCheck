import os
import hmac
import html
import time
import functools
import streamlit as st

try:                                   # on Streamlit Cloud the settings come from the app's Secrets
    for _k in ("GEMINI_API_KEY", "GEMINI_MODEL", "OLLAMA_MODEL", "VICHECK_BACKEND", "APP_USERNAME", "APP_PASSWORD", "APP_HINT"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

from vicheck import (KnowledgeBase, generate_draft, extract_claims, verify_claim, backend_name,
                     ask_llm, has_gemini_key, ollama_available, resolve_backend)

st.set_page_config(page_title="ViCheck", page_icon="\u2713", layout="centered")

# ------------------------------------------------------------------ styling
GREEN, AMBER, RED, INDIGO = "#16a34a", "#d97706", "#dc2626", "#4f46e5"
st.markdown(f"""
<style>
  #MainMenu, footer {{ visibility: hidden; }}
  .block-container {{ max-width: 840px; padding-top: 2.2rem; padding-bottom: 4rem; }}
  .vc-hero h1 {{ font-size: 2.6rem; font-weight: 700; letter-spacing: -0.03em; margin: 0;
                 background: linear-gradient(90deg, {INDIGO}, #0ea5e9); -webkit-background-clip: text;
                 -webkit-text-fill-color: transparent; }}
  .vc-hero p {{ margin: .35rem 0 1.4rem 0; font-size: 1.05rem; opacity: .7; }}
  .vc-card {{ border: 1px solid rgba(127,127,127,.22); background: rgba(127,127,127,.06);
              border-radius: 14px; padding: 1.1rem 1.3rem; margin: .7rem 0; }}
  .vc-label {{ font-size: .72rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; opacity: .6; margin-bottom: .45rem; }}
  .vc-score {{ display: flex; align-items: center; gap: 1.4rem; }}
  .vc-score .num {{ font-size: 2.8rem; font-weight: 700; line-height: 1; }}
  .vc-bar {{ flex: 1; height: 10px; border-radius: 99px; background: rgba(127,127,127,.2); overflow: hidden; }}
  .vc-bar > div {{ height: 100%; border-radius: 99px; }}
  .vc-sub {{ font-size: .9rem; opacity: .7; margin-top: .5rem; }}
  .vc-pills {{ display: flex; gap: .5rem; flex-wrap: wrap; margin-top: .8rem; }}
  .vc-pill {{ font-size: .8rem; font-weight: 600; padding: .22rem .7rem; border-radius: 99px; }}
  .vc-claim {{ border-left: 4px solid; border-radius: 10px; padding: .75rem 1rem; margin: .5rem 0; background: rgba(127,127,127,.06); }}
  .vc-badge {{ display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
               padding: .12rem .55rem; border-radius: 6px; margin-bottom: .3rem; }}
  .vc-claim .txt {{ font-size: 1rem; line-height: 1.5; }}
  .vc-draft {{ font-size: 1rem; line-height: 1.65; }}
  .vc-empty {{ text-align: center; padding: 1.6rem 1rem; opacity: .75; }}
  .vc-logo {{ width: 54px; height: 54px; border-radius: 16px; margin: 0 auto 1rem auto; display: flex; align-items: center;
              justify-content: center; font-size: 1.7rem; color: white; font-weight: 700;
              background: linear-gradient(135deg, {INDIGO}, #0ea5e9); box-shadow: 0 8px 24px {INDIGO}44; }}
  .vc-login h2 {{ text-align: center; margin: 0; font-weight: 700; letter-spacing: -0.02em; }}
  .vc-login p {{ text-align: center; opacity: .65; margin: .3rem 0 1.2rem 0; font-size: .95rem; }}
  .vc-stat {{ font-size: .9rem; opacity: .75; }}
  section[data-testid="stSidebar"] .vc-step {{ display: flex; gap: .7rem; margin: .7rem 0; font-size: .92rem; line-height: 1.4; }}
  section[data-testid="stSidebar"] .vc-step b {{ min-width: 1.5rem; height: 1.5rem; border-radius: 99px; background: {INDIGO}22;
        color: {INDIGO}; display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; }}
</style>
""", unsafe_allow_html=True)

STYLE = {  # label -> (colour, text shown)
    "Supported":     (GREEN, "Supported"),
    "Not Mentioned": (AMBER, "Not in document"),
    "Contradicted":  (RED,   "Contradicted"),
}
tint = lambda colour, alpha="1f": f"{colour}{alpha}"

# ------------------------------------------------------------------ login (only if APP_PASSWORD is set)
def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))

def login_page():
    _, mid, _ = st.columns([1, 2.2, 1])
    with mid:
        st.markdown('<div class="vc-card vc-login"><div class="vc-logo">\u2713</div><h2>Welcome to ViCheck</h2>'
                    '<p>Sign in to audit AI answers against a source document.</p></div>', unsafe_allow_html=True)
        with st.form("login_form"):
            user = st.text_input("Username", key="login_user")
            pw = st.text_input("Password", type="password", key="login_pass")
            go = st.form_submit_button("Sign in", use_container_width=True)
        if go:
            ok_user = _same(user.strip(), os.environ.get("APP_USERNAME", "demo"))
            ok_pw = _same(pw, os.environ["APP_PASSWORD"])
            if ok_user and ok_pw:
                st.session_state["auth_user"] = user.strip()
                st.rerun()
            else:
                time.sleep(1)
                st.error("Incorrect username or password.")
        hint = os.environ.get("APP_HINT")
        if hint:
            st.caption(hint)

AUTH_ON = bool(os.environ.get("APP_PASSWORD"))
if AUTH_ON and not st.session_state.get("auth_user"):
    login_page()
    st.stop()

# ------------------------------------------------------------------ knowledge base
@st.cache_resource(show_spinner="Preparing the knowledge base...")
def get_kb():
    return KnowledgeBase("knowledge.txt")

kb = get_kb()

@st.cache_data(ttl=20, show_spinner=False)
def _ollama_ok():
    return ollama_available()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    if AUTH_ON:
        st.markdown(f"**Signed in as** {html.escape(st.session_state['auth_user'])}")
        if st.button("Sign out", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        st.markdown("---")
    st.markdown("### How it works")
    for i, t in enumerate([
        "<b>Search</b> &mdash; finds the passages in the document that relate to your question.",
        "<b>Draft</b> &mdash; the AI writes an answer using only those passages.",
        "<b>Split</b> &mdash; the answer is broken into single, checkable claims.",
        "<b>Audit</b> &mdash; every claim is checked against the source and labelled.",
    ], 1):
        st.markdown(f'<div class="vc-step"><b>{i}</b><span>{t}</span></div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### AI mode")
    options = {}
    if has_gemini_key():
        options["Online \u00b7 Gemini"] = "gemini"
    if _ollama_ok():
        options["Offline \u00b7 Ollama"] = "ollama"
    if not options:
        BACKEND = None
        st.error("No AI is available yet. Add a Gemini key (online) or start Ollama (offline). See the guide.")
    elif len(options) == 1:
        BACKEND = list(options.values())[0]
        st.caption(f"Using: {backend_name(BACKEND)}")
    else:
        labels = list(options)
        default = 0 if resolve_backend() == "gemini" else 1
        BACKEND = options[st.radio("Choose how the AI runs", labels, index=default, label_visibility="collapsed")]
        st.caption(backend_name(BACKEND))

# ------------------------------------------------------------------ hero
st.markdown('<div class="vc-hero"><h1>ViCheck</h1>'
            '<p>Every claim in an AI answer, checked against the source document.</p></div>', unsafe_allow_html=True)

tab_audit, tab_doc, tab_about = st.tabs(["Audit", "Document", "About"])

# ------------------------------------------------------------------ pipeline (with live progress)
def run_audit(q):
    llm = functools.partial(ask_llm, backend=BACKEND)
    with st.status("Auditing the answer...", expanded=True) as status:
        st.write("Searching the document")
        ctx = kb.retrieve(q, k=3)
        context = "\n\n".join(ctx)
        st.write("Drafting an answer from the passages")
        draft = generate_draft(q, context, llm)
        st.write("Splitting the answer into claims")
        claims = extract_claims(draft, llm)
        results = []
        for i, c in enumerate(claims, 1):
            st.write(f"Checking claim {i} of {len(claims)}")
            results.append((c, verify_claim(c, context, llm)))
        status.update(label="Audit complete", state="complete", expanded=False)
    score = (sum(l == "Supported" for _, l in results) / len(results)) if results else 0.0
    return {"q": q, "draft": draft, "results": results, "score": score, "context": ctx}

def _examples(n=4):
    try:
        return [l.strip() for l in open("eval_questions.txt", encoding="utf-8") if l.strip()][:n]
    except OSError:
        return []

def _use_example(q):
    st.session_state["q"] = q

# ------------------------------------------------------------------ AUDIT tab
with tab_audit:
    query = st.text_input("Ask a question about the document", key="q",
                          placeholder="Type a question and press Enter", label_visibility="collapsed")
    ex = _examples()
    if ex and not query:
        st.caption("Try an example")
        cols = st.columns(2)
        for i, q in enumerate(ex):
            cols[i % 2].button(q, key=f"ex{i}", on_click=_use_example, args=(q,), use_container_width=True)

    if query and BACKEND is None:
        st.error("No AI is available yet. Add a Gemini key (online) or start Ollama (offline).")
    elif query:
        if st.session_state.get("last_q") != (query, BACKEND):
            try:
                st.session_state["out"] = run_audit(query)
                st.session_state["last_q"] = (query, BACKEND)
            except Exception as e:
                st.error(f"The AI could not answer: {e}")
                st.stop()
        out = st.session_state["out"]
        results, score = out["results"], out["score"]
        counts = {k: sum(1 for _, l in results if l == k) for k in STYLE}
        colour = GREEN if score >= 0.8 else AMBER if score >= 0.5 else RED
        verdict = ("Well supported by the document" if score >= 0.8
                   else "Partly supported \u2014 check the flagged claims" if score >= 0.5
                   else "Mostly unsupported \u2014 do not rely on this answer")
        if not results:
            verdict, colour = "No checkable claims were found", AMBER

        pills = "".join(
            f'<span class="vc-pill" style="background:{tint(STYLE[k][0])};color:{STYLE[k][0]}">{counts[k]} {STYLE[k][1].lower()}</span>'
            for k in STYLE)
        st.markdown(f"""
        <div class="vc-card">
          <div class="vc-label">Reliability</div>
          <div class="vc-score">
            <div class="num" style="color:{colour}">{score:.0%}</div>
            <div class="vc-bar"><div style="width:{score*100:.0f}%;background:{colour}"></div></div>
          </div>
          <div class="vc-sub">{verdict}</div>
          <div class="vc-pills">{pills}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="vc-label" style="margin-top:1.4rem">Claim-by-claim audit</div>', unsafe_allow_html=True)
        for claim, label in results:
            c, txt = STYLE[label]
            st.markdown(f"""
            <div class="vc-claim" style="border-left-color:{c}">
              <span class="vc-badge" style="background:{tint(c)};color:{c}">{txt}</span>
              <div class="txt">{html.escape(claim)}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="vc-card" style="margin-top:1.4rem">
          <div class="vc-label">Original AI answer (before checking)</div>
          <div class="vc-draft">{html.escape(out['draft'])}</div>
        </div>""", unsafe_allow_html=True)
        with st.expander("Evidence \u2014 passages retrieved from the document"):
            for p in out["context"]:
                st.markdown(f'<div class="vc-claim" style="border-left-color:{INDIGO}"><div class="txt">{html.escape(p)}</div></div>',
                            unsafe_allow_html=True)
    elif not ex:
        st.markdown('<div class="vc-card vc-empty">Ask a question to see it audited claim by claim.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ DOCUMENT tab
with tab_doc:
    words = sum(len(c.split()) for c in kb.chunks)
    st.markdown(f'<div class="vc-stat">The AI may only use this document: <b>{len(kb.chunks)}</b> passages, <b>{words}</b> words.</div>',
                unsafe_allow_html=True)
    for i, c in enumerate(kb.chunks, 1):
        title = c if len(c) < 80 else c[:77] + "..."
        with st.expander(f"{i}. {title}"):
            st.write(c)

# ------------------------------------------------------------------ ABOUT tab
with tab_about:
    st.markdown("""
**ViCheck** is a self-auditing RAG agent. After the AI answers from a document, ViCheck breaks the answer into single
claims and checks each one against that same document.
""")
    st.markdown('<div class="vc-label" style="margin-top:1rem">What the labels mean</div>', unsafe_allow_html=True)
    meaning = {"Supported": "the document says this", "Not Mentioned": "the document does not cover this",
               "Contradicted": "the document says the opposite"}
    for lab, (c, txt) in STYLE.items():
        st.markdown(f'<span class="vc-badge" style="background:{tint(c)};color:{c}">{txt}</span> '
                    f'<span style="opacity:.8">{meaning[lab]}</span>', unsafe_allow_html=True)
    st.markdown('<div class="vc-label" style="margin-top:1.4rem">Good to know</div>', unsafe_allow_html=True)
    st.markdown("""
- The checker is also an AI model, so it can still make mistakes. It shows its evidence so you can verify.
- It checks claims against the loaded document only. It does not know whether the document itself is correct.
- This is a demonstration, not professional or legal advice.
""")