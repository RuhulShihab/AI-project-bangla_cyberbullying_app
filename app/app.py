import html

import pandas as pd
import streamlit as st

from model import predict, train

st.set_page_config(page_title="Bangla Cyberbullying Detector", page_icon="🛡️", layout="centered")


@st.cache_resource(show_spinner="Model training...")
def load():
    return train()


vec, clf, metrics = load()

COLORS = {"none": "#2e7d32", "low": "#f9a825", "medium": "#ef6c00", "high": "#c62828"}

st.title("🛡️ Bangla Cyberbullying Detector")
st.caption("Explainable detection + severity analysis (TF-IDF + Logistic Regression)")

with st.sidebar:
    st.header("Model info")
    st.metric("Accuracy", f"{metrics['Accuracy']*100:.1f}%")
    st.metric("F1-score", f"{metrics['F1']:.2f}")
    st.write(f"Precision: {metrics['Precision']:.2f}  \nRecall: {metrics['Recall']:.2f}")
    st.caption(f"Train: {metrics['train_size']} | Test: {metrics['test_size']}")
    st.divider()
    st.caption(
        "The severity level is determined heuristically based on the model's confidence score (Low < 65%, Medium < 80%, High 80%+), rather than being human-annotated."
    )

EXAMPLES = [
    "আয়, চল- তোকে আজ মাইর খাওয়ামু।",
    "আমারে নিবা মাঝি লগে? ব্রীজ হইছে, ব্রীজ দিয়া যা।",
    "আজ খুব সুন্দর একটি দিন, সবাইকে শুভেচ্ছা।",
]
if "text" not in st.session_state:
    st.session_state.text = ""

st.write("Write an example to try:")
cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(f"Example {i+1}", use_container_width=True):
        st.session_state.text = ex

text = st.text_area("Bangla text likho:", key="text", height=120,
                    placeholder="এখানে বাংলা লেখা দিন...")

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Write something before this.")
    else:
        r = predict(text, vec, clf)
        color = COLORS[r["level"]]
        offensive = r["prob"] >= 0.5

        st.markdown(
            f"<div style='padding:16px;border-radius:10px;background:{color}22;"
            f"border:2px solid {color}'><span style='font-size:22px;font-weight:700;color:{color}'>"
            f"{'🚨 Offensive' if offensive else '✅ Non-offensive'}</span><br>"
            f"Severity: <b>{r['label']}</b></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.write(f"Probability of being offensive: **{r['prob']*100:.1f}%**")
        st.progress(min(max(r["prob"], 0.0), 1.0))

        st.subheader("Why this result? (Explanation)")
        st.caption("🔴 Words that push towards being offensive  |  🟢 Toward being non-offensive")
        spans = []
        for w, s in r["word_scores"]:
            a = min(abs(s) / 1.2, 1.0) * 0.75
            if s > 0.05:
                bg = f"rgba(220,50,50,{a:.2f})"
            elif s < -0.05:
                bg = f"rgba(40,160,70,{a:.2f})"
            else:
                bg = "transparent"
            spans.append(
                f"<span style='background:{bg};padding:2px 4px;border-radius:4px;margin:1px'>"
                f"{html.escape(w)}</span>"
            )
        st.markdown(f"<div style='font-size:20px;line-height:2.2'>{' '.join(spans)}</div>",
                    unsafe_allow_html=True)

        if r["top"]:
            df = pd.DataFrame(r["top"], columns=["Shobdo", "Impact"]).set_index("Shobdo")
            st.bar_chart(df)
