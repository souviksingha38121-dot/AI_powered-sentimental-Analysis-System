"""Retrain the sentiment pipeline from the command line (same method as the notebook).

    python train.py                      # uses data/reviews.csv, writes models/*
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from text_utils import clean_text

SEED = 42
ROOT = Path(__file__).resolve().parent


def main(data_path, out_dir):
    df = pd.read_csv(data_path)
    # The raw file repeats the same 300 reviews ~33x each: de-duplicate BEFORE splitting to avoid leakage.
    df = df.drop_duplicates("review_text").dropna(subset=["review_text", "sentiment"])
    X, y = df["review_text"], df["sentiment"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    base = {"vec": [TfidfVectorizer(preprocessor=clean_text), CountVectorizer(preprocessor=clean_text)],
            "vec__ngram_range": [(1, 1), (1, 2)]}
    grid_params = [
        {**base, "clf": [LogisticRegression(max_iter=2000)], "clf__C": [0.1, 1, 10, 100]},
        {**base, "clf": [MultinomialNB()], "clf__alpha": [0.1, 0.5, 1.0]},
        {**base, "clf": [RandomForestClassifier(random_state=SEED)], "clf__n_estimators": [100, 300]},
    ]
    grid = GridSearchCV(Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression())]), grid_params,
                        cv=cv, n_jobs=-1, refit="neg_log_loss",
                        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy", "neg_log_loss": "neg_log_loss"})
    grid.fit(X_tr, y_tr)
    best = grid.best_estimator_

    pred, proba = best.predict(X_te), best.predict_proba(X_te)
    p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro")
    cvres = cross_validate(best, X_tr, y_tr, cv=cv, scoring="f1_macro")
    print(classification_report(y_te, pred, digits=4))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, out_dir / "sentiment_pipeline.pkl")
    metrics = {
        "model": type(best.named_steps["clf"]).__name__,
        "vectoriser": type(best.named_steps["vec"]).__name__,
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in grid.best_params_.items()
                        if k not in ("vec", "clf")},
        "classes": list(best.classes_), "n_unique_reviews": int(len(df)),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "cv_f1_macro_mean": float(cvres["test_score"].mean()),
        "test_accuracy": float(accuracy_score(y_te, pred)), "test_precision_macro": float(p),
        "test_recall_macro": float(r), "test_f1_macro": float(f1),
        "test_roc_auc_macro": float(roc_auc_score(y_te, proba, multi_class="ovr", average="macro")),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved model + metrics to", out_dir, "|", metrics["model"], metrics["best_params"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "reviews.csv")
    ap.add_argument("--out", default=ROOT / "models")
    a = ap.parse_args()
    main(a.data, a.out)
