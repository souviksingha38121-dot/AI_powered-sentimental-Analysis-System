"""Shared text-preprocessing helpers.

This module is imported by the notebook, the training script and the Streamlit
app. The saved pipeline stores a *reference* to `clean_text`, so this file must
be importable (i.e. sit next to app.py) whenever the pipeline is loaded.
"""
import re

# Words that are normally "stop words" but carry sentiment, so we keep them.
_KEEP = {"not", "no", "nor", "never", "n't", "cannot", "very", "too", "only",
         "against", "but", "few", "more", "most", "just"}

# scikit-learn's English stop-word list minus the sentiment-bearing words above.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATION_SAFE_STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) - _KEEP)

_CONTRACTIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"n't\b", " not"),
]


def clean_text(text: str) -> str:
    """Light-weight cleaning used before vectorisation.

    1. lower-case            -> "Great" and "great" become the same token
    2. expand n't contractions -> "don't" becomes "do not" so negation survives
    3. drop punctuation/digits -> they add noise, not sentiment, in this dataset
    4. collapse whitespace
    Stemming/lemmatising is intentionally NOT applied (see notebook for why).
    """
    text = str(text).lower()
    for pattern, repl in _CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
