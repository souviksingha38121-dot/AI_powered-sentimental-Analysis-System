# AI-Powered Sentiment Analysis System

Classify a customer review as **Positive**, **Negative** or **Neutral** using classical NLP + machine learning
(Bag of Words / TF-IDF + scikit-learn), served through a small **Streamlit** web app.
This is the Month 2 project: an end-to-end ML workflow, deliberately without deep learning or external AI APIs.

## Project structure

```
sentiment-analysis/
├── data/reviews.csv                    # provided dataset (10,000 rows)
├── notebooks/sentiment_analysis.ipynb  # full workflow with outputs (cleaning -> EDA -> models -> evaluation)
├── models/
│   ├── sentiment_pipeline.pkl          # serialised scikit-learn pipeline (vectoriser + classifier)
│   └── metrics.json                    # evaluation summary shown in the app sidebar
├── reports/
│   ├── evaluation_report.md            # model comparison + justification of the final model
│   └── *.png                           # figures (class balance, confusion matrix, ROC, ...)
├── text_utils.py                       # clean_text() preprocessing, shared by notebook / training / app
├── predictor.py                        # load_pipeline() and predict_sentiment() used by the app
├── train.py                            # retrain from the command line (same method as the notebook)
├── app.py                              # Streamlit application
├── requirements.txt
└── README.md
```

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                                    # launch the app (uses the saved model)
jupyter notebook notebooks/sentiment_analysis.ipynb     # read / re-run the analysis
python train.py                                         # optional: retrain and overwrite models/*
```

The app loads `models/sentiment_pipeline.pkl`; nothing is retrained at start-up.
The pipeline references `text_utils.clean_text`, so keep `text_utils.py` next to `app.py`.

## Dataset

| Column | Description |
|---|---|
| `review_id` | unique id |
| `review_text` | review text (the **only** model input) |
| `sentiment` | target: Positive / Negative / Neutral |
| `category`, `source` | metadata (not used: they show no relationship with sentiment) |

**Important data finding:** the 10,000 rows contain only **300 unique review texts** (about 33 copies each; no text has two
different labels). Splitting the raw rows at random would put identical reviews in both train and test (100% overlap),
so the data is **de-duplicated before splitting**. Classes are perfectly balanced (100 / 100 / 100 unique reviews).
The reviews are also templated (short stock phrases combined in different ways), which is why scores are so high.

## Workflow

1. **Cleaning** - checked missing values (none), duplicates (9,700 duplicated texts), label conflicts (none); de-duplicated.
2. **EDA** - class balance, review length, top words per class, sentiment vs. category/source.
3. **Preprocessing** (`text_utils.clean_text`) - lower-case, expand `n't` contractions, strip punctuation/digits. Negations
   (*not, no, never*) are deliberately kept because they flip sentiment; no stemming (tiny vocabulary).
4. **Features** - Bag of Words and TF-IDF compared, with unigrams and unigrams+bigrams.
5. **Models** - Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, compared by 5-fold stratified CV.
6. **Tuning** - Grid Search (36 candidates x 5 folds) over vectoriser, n-gram range and model hyper-parameters.
7. **Evaluation** - accuracy, precision, recall, F1, confusion matrix, one-vs-rest ROC/AUC on a held-out test set.
8. **Serialisation** - one `Pipeline(vectoriser -> classifier)` saved with `joblib`.
9. **App** - Streamlit UI with prediction, confidence and per-class probabilities.

## Final model and results

**Multinomial Naive Bayes (alpha = 0.1) on TF-IDF with unigrams + bigrams.**

| Metric | Value |
|---|---|
| 5-fold CV macro-F1 (training set) | 0.996 +/- 0.008 |
| Test accuracy (60 unseen reviews) | 1.000 |
| Test macro precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| Test macro ROC-AUC | 1.000 |

Details, the full model comparison and the reasoning behind the choice are in [`reports/evaluation_report.md`](reports/evaluation_report.md).

![Confusion matrix](reports/confusion_matrix.png)
![ROC curves](reports/roc_curves.png)

## Limitations - please read

* **Perfect test scores should not be read as real-world accuracy.** The model learned from only 300 unique, templated
  reviews (vocabulary of about 270 words), and the 60-review test set comes from the same templates. A single misclassification
  would change accuracy by 1.7 points, and CV (99.6%) is a more cautious estimate than the test score.
* **It struggles with wording unlike the training data.** In hand-written checks it handled clearly worded reviews well, but
  "The package arrived on Tuesday." was labelled Negative (51% confidence) and "I don't like it" was labelled Positive
  (51% confidence). The app shows a low-confidence notice for predictions under 60%.
* Reviews with no known words (or empty text) give an essentially uniform probability; the app refuses empty input.
* To make the system useful on real reviews, collect far more *distinct* reviews (thousands of unique texts), then retrain with
  `python train.py`.

## App screenshots

Screenshots of the running app were not captured when this project was generated. After `streamlit run app.py`, add
screenshots to `reports/` and link them here.

## Questions you should be able to answer in the demo

* **What is sentiment analysis?** Automatically deciding whether text expresses a positive, negative or neutral opinion.
* **How does preprocessing work, and why?** See the table in notebook section 3: each step is justified; negations are kept on purpose.
* **How do BoW / TF-IDF create features?** BoW counts each vocabulary word per review; TF-IDF scales those counts down for
  words common to many reviews and up for distinctive ones. Result: one numeric vector per review.
* **Why this model?** Best cross-validated log-loss among models that were statistically tied on F1; fast, simple, outputs
  well-behaved probabilities (see the evaluation report).
* **What do the metrics mean?** Precision = correct among predicted-as-class; recall = found among truly-in-class; F1 = their
  harmonic mean; the confusion matrix shows which classes get mixed up; ROC-AUC measures how well probabilities rank a class above the rest.
* **Why cross-validation and Grid Search?** CV gives a more stable estimate than one split; Grid Search picks settings using CV
  so the test set stays untouched.
* **How is the model saved and used?** `joblib.dump` stores the fitted pipeline; `app.py` calls `joblib.load` once (cached)
  and runs `predict_proba` on the raw text.
