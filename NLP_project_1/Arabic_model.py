"""Arabic sentiment model."""
import os
import joblib
import Preprocessing_pipeline  # noqa: F401  (needed to load the weights)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Arabic_model_weights.pkl")


class ArabicSentimentModel:
    def __init__(self, path=WEIGHTS):
        self.pipeline = joblib.load(path)

    def predict(self, text):
        label = self.pipeline.predict([text])[0]
        return str(label).capitalize()
