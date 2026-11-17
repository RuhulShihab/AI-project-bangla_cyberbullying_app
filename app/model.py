"""Model + explanation logic (no Streamlit dependency, so it can be tested alone)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "Bangla_Corpus.csv"
# Keep full Bangla words (the notebook's default pattern cut off vowel signs)
TOKEN_RE = r"[\u0980-\u09FFa-zA-Z0-9]+"


def clean(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", str(text))
    return text.replace("^", "")


def train():
    df = pd.read_csv(DATA_PATH)[["text", "target"]].dropna().drop_duplicates()
    df["text"] = df["text"].map(clean)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=261
    )
    vec = TfidfVectorizer(token_pattern=TOKEN_RE, ngram_range=(1, 2),
                          min_df=2, sublinear_tf=True)
    A_tr = vec.fit_transform(X_tr)
    clf = LogisticRegression(C=3.0, max_iter=1000).fit(A_tr, y_tr)
    pred = clf.predict(vec.transform(X_te))
    metrics = {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "train_size": len(X_tr), "test_size": len(X_te),
    }
    return vec, clf, metrics


def severity(p: float):
    """Heuristic severity from model confidence (not human-annotated severity)."""
    if p < 0.5:
        return "Non-offensive", "none"
    if p < 0.65:
        return "Low", "low"
    if p < 0.80:
        return "Medium", "medium"
    return "High", "high"


def predict(text, vec, clf):
    text = clean(text)
    X = vec.transform([text])
    p = float(clf.predict_proba(X)[0, 1])
    label, level = severity(p)

    # Explanation: per-feature contribution = tfidf value * coefficient
    names = vec.get_feature_names_out()
    row = X.tocoo()
    contrib = {names[j]: float(v * clf.coef_[0][j]) for j, v in zip(row.col, row.data)}
    # score each word in the text (unigram contribution)
    words = re.findall(TOKEN_RE, text)
    word_scores = [(w, contrib.get(w.lower(), contrib.get(w, 0.0))) for w in words]
    top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
    return {"prob": p, "label": label, "level": level,
            "word_scores": word_scores, "top": top}
