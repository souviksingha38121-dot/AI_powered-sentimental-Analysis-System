"""Streamlit app: type a review, get Positive / Negative / Neutral with a confidence score.

Run with:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from predictor import LOW_CONFIDENCE, load_metrics, load_pipeline, predict_sentiment

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="centered")

STYLE = {
    "Positive": ("😊", "#2a9d8f"),
    "Negative": ("😞", "#d1495b"),
    "Neutral": ("😐", "#6c757d"),
}
EXAMPLES = {
    "Positive": "The product works perfectly and feels well made. It has been a good experience so far.",
    "Negative": "The delivery was late and the package arrived damaged.",
    "Neutral": "The product comes with a charging adapter and a short cable.",
}


@st.cache_resource(show_spinner="Loading model...")
def get_pipeline():
    return load_pipeline()


try:
    pipeline = get_pipeline()
except FileNotFoundError:
    st.error("Trained model not found. Run the notebook (or `python train.py`) first to create "
             "`models/sentiment_pipeline.pkl`.")
    st.stop()

metrics = load_metrics()

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About the model")
    if metrics:
        st.write(f"**Classifier:** {metrics['model']}")
        st.write(f"**Features:** {metrics['vectoriser']} (n-grams {tuple(metrics['best_params']['vec__ngram_range'])})")
        st.write(f"**Cross-validated macro-F1:** {metrics['cv_f1_macro_mean']:.3f}")
        st.write(f"**Test accuracy:** {metrics['test_accuracy']:.3f}")
        st.caption(f"Trained on {metrics['n_train']} unique reviews, tested on {metrics['n_test']}.")
    st.divider()
    st.caption("Scores are very high because the training data is small and templated. "
               "Expect lower accuracy on reviews worded very differently.")

# ----------------------------------------------------------------- main page
st.title("💬 Review Sentiment Analyzer")
st.write("Enter a customer review and the model will classify it as **Positive**, **Negative** or **Neutral**.")

if "review" not in st.session_state:
    st.session_state["review"] = ""

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    if col.button(f"{STYLE[label][0]} {label}", use_container_width=True):
        st.session_state["review"] = text

review = st.text_area("Your review", key="review", height=120,
                      placeholder="e.g. The battery drains quickly and does not last as advertised.")

if st.button("Analyze", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        label, confidence, scores = predict_sentiment(pipeline, review)
        emoji, color = STYLE.get(label, ("", "#333"))

        st.markdown(
            f"<div style='padding:1rem 1.25rem;border-radius:12px;border:2px solid {color};'>"
            f"<div style='font-size:0.9rem;color:#888'>Predicted sentiment</div>"
            f"<div style='font-size:2rem;font-weight:700;color:{color}'>{emoji} {label}</div>"
            f"<div style='font-size:1rem'>Confidence: <b>{confidence:.1%}</b></div></div>",
            unsafe_allow_html=True,
        )
        if confidence < LOW_CONFIDENCE:
            st.info("The model is not very sure about this one - the wording may be unlike what it was trained on.")

        st.subheader("Probability by class")
        chart_df = pd.DataFrame({"Probability": scores}).reindex(["Negative", "Neutral", "Positive"])
        st.bar_chart(chart_df, y="Probability", horizontal=True)

        with st.expander("Show details"):
            from text_utils import clean_text
            st.write("**Text after preprocessing** (what the vectoriser sees):")
            st.code(clean_text(review))
            st.dataframe(chart_df.style.format("{:.1%}"), use_container_width=True)
