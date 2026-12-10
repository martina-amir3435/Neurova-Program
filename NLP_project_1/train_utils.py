
"""Shared training utilities for Arabic/English sentiment analysis."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


# --------------------------------------------------
# Feature extraction
# --------------------------------------------------

def word_char_features(preprocessor):
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                preprocessor=preprocessor,
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                max_features=200000
            )
        ),
        (
            "char",
            TfidfVectorizer(
                preprocessor=preprocessor,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                sublinear_tf=True,
                max_features=100000
            )
        )
    ])


# --------------------------------------------------
# Training
# --------------------------------------------------

def train(X, y, features, weights_file):

    labels = ["negative", "neutral", "positive"]

    # Split data
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Pipeline
    pipe = Pipeline([
        ("features", features),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    # Compare classifiers
    grid = [
        {
            "clf": [MultinomialNB()],
            "clf__alpha": [0.1, 0.5, 1.0]
        },
        {
            "clf": [LogisticRegression(max_iter=2000)],
            "clf__C": [0.5, 1, 2],
            "clf__class_weight": [
                "balanced",
                {
                    "negative": 1.0,
                    "neutral": 1.5,
                    "positive": 1.0
                },
                {
                    "negative": 1.0,
                    "neutral": 2.0,
                    "positive": 1.0
                },
                {
                    "negative": 1.0,
                    "neutral": 2.5,
                    "positive": 1.0
                }
            ]
        },
        {
            "clf": [LinearSVC(class_weight="balanced")],
            "clf__C": [0.25, 0.5, 1, 2]
        }
    ]

    # Grid search using Macro F1
    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    print("\nStarting Grid Search...")
    search.fit(X_tr, y_tr)

    best = search.best_estimator_

    print("\nBest Model:")
    print(search.best_params_)

    print(
        "Best CV Macro-F1:",
        round(search.best_score_, 4)
    )

    # Predictions
    pred = best.predict(X_te)

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    print("\nTest Accuracy:")
    print(round(accuracy_score(y_te, pred), 4))

    print("\nTest Macro-F1:")
    print(round(f1_score(y_te, pred, average="macro"), 4))

    print("\nTest Weighted-F1:")
    print(round(f1_score(y_te, pred, average="weighted"), 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_te,
            pred,
            labels=labels,
            target_names=labels,
            digits=4,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_te,
        pred,
        labels=labels
    )

    print("\nConfusion Matrix:")
    print(
        pd.DataFrame(
            cm,
            index=["Actual " + x for x in labels],
            columns=["Predicted " + x for x in labels]
        )
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    disp.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("Sentiment Analysis - Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # Inspect Neutral errors
    # --------------------------------------------------

    results = pd.DataFrame({
        "text": X_te.reset_index(drop=True),
        "actual": y_te.reset_index(drop=True),
        "predicted": pred
    })

    neutral_errors = results[
        (results["actual"] == "neutral") &
        (results["predicted"] != "neutral")
    ]

    print("\nNeutral Misclassified Examples:")
    print(
        neutral_errors[
            ["text", "actual", "predicted"]
        ].head(30).to_string(index=False)
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    joblib.dump(
        best,
        weights_file,
        compress=3
    )

    print("\nModel saved to:", weights_file)

    return best
