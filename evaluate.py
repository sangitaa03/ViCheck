"""Produces the real numbers for Table 4.1 in your report.
Step 1:  python evaluate.py run     -> makes results.csv (claims + ViCheck labels)
Step 2:  open results.csv, fill the 'human_label' column (Supported / Not Mentioned / Contradicted)
         by checking each claim against knowledge.txt yourself
Step 3:  python evaluate.py score   -> prints accuracy and the other Table 4.1 numbers
"""
import sys
import pandas as pd
from vicheck import KnowledgeBase, run_pipeline

QUESTIONS = "eval_questions.txt"     # one question per line (write 10-20)

def run():
    kb = KnowledgeBase("knowledge.txt")
    rows = []
    for q in [l.strip() for l in open(QUESTIONS, encoding="utf-8") if l.strip()]:
        out = run_pipeline(q, kb)
        for claim, label in out["results"]:
            rows.append({"question": q, "claim": claim, "vicheck_label": label, "human_label": "",
                         "seconds_baseline": round(out["seconds_baseline"], 1),
                         "seconds_total": round(out["seconds_total"], 1)})
        print("done:", q)
    pd.DataFrame(rows).to_csv("results.csv", index=False)
    print("Saved results.csv - now fill the human_label column.")

def score():
    df = pd.read_csv("results.csv").dropna(subset=["human_label"])
    df = df[df.human_label.str.strip() != ""]
    n_q = df.question.nunique()
    acc = (df.vicheck_label == df.human_label).mean() * 100
    bad = df[df.human_label != "Supported"]                    # truly unsupported claims
    caught = (bad.vicheck_label != "Supported").mean() * 100 if len(bad) else float("nan")
    missed = (bad.vicheck_label == "Supported").sum()
    per_q = df.groupby("question")[["seconds_baseline", "seconds_total"]].first()
    print(f"Number of test questions:                     {n_q}")
    print(f"Claims checked:                               {len(df)}")
    print(f"Claim-verification accuracy:                  {acc:.1f} %")
    print(f"Unsupported claims correctly flagged:         {caught:.1f} %  ({len(bad)} truly unsupported)")
    print(f"Unflagged hallucinated claims (ViCheck):      {missed / len(df) * 100:.1f} %")
    print(f"Unflagged hallucinated claims (baseline RAG): {len(bad) / len(df) * 100:.1f} %  (baseline flags nothing)")
    print(f"Avg time baseline / ViCheck (s):              {per_q.seconds_baseline.mean():.1f} / {per_q.seconds_total.mean():.1f}")

if __name__ == "__main__":
    {"run": run, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()