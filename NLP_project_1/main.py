"""Usage: python main.py            (interactive)
          python main.py "text"     (single text)"""
import re
import sys

from Arabic_model import ArabicSentimentModel
from English_model import EnglishSentimentModel
from language_detector import LanguageDetector


def main():
    detector = LanguageDetector()
    models = {"Arabic": ArabicSentimentModel(), "English": EnglishSentimentModel()}

    def analyze(text):
        if not re.search(r"[A-Za-z\u0621-\u064A]", text):
            print("Please enter Arabic or English text.")
            return
        language = detector.predict(text)
        print(f"User Text: {text}")
        print(f"Language: {language}")
        print(f"Sentiment Classification: {models[language].predict(text)}")

    if len(sys.argv) > 1:
        analyze(" ".join(sys.argv[1:]))
        return
    print("Enter text (empty line to quit)")
    while text := input("\n> ").strip():
        analyze(text)


if __name__ == "__main__":
    main()