"""Language detector (Arabic / English)."""
import os
import joblib
import Preprocessing_pipeline  # noqa: F401  (needed to load the weights)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Language_classifier_weights.pkl")


class LanguageDetector:
    def __init__(self, path=WEIGHTS):
        self.pipeline = joblib.load(path)

    def predict(self, text):
        label = self.pipeline.predict([text])[0]
        return "Arabic" if label == "ar" else "English"
