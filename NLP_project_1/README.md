# Arabic / English Sentiment Analysis (Classical NLP)

Detects whether a text is Arabic or English, then classifies its sentiment with a language specific model.

```mermaid
flowchart LR
    A[User text] --> B{Language detector}
    B -- Arabic --> C[Arabic model] --> E[Positive / Negative / Neutral]
    B -- English --> D[English model] --> F[Positive / Negative]
```

## Results

| Model | Classifier | CV macro-F1 | Test accuracy |
|---|---|---|---|
| Language detector | Multinomial NB (alpha=0.1) | 0.9989 | 99.88% |
| English sentiment | Linear SVM (C=0.25) | 0.8975 | 90.22% |
| Arabic sentiment | Logistic Regression (C=1) | 0.6340 | 80.62% |

The neutral class is only about 5% of the data, which lowers macro-F1.

## Quick start

```bash
pip install -r requirements.txt
python main.py                          # interactive, empty line to quit
python main.py "The movie was excellent"
```

```text
User Text: The movie was excellent
Language: English
Sentiment Classification: Positive
```


## How it works

| Step | Details |
|---|---|
| Arabic preprocessing | Diacritics/tatweel removal, letter normalization, elongation reduction, stop-words, prefix stripping |
| English preprocessing | Lowercasing, n't contraction expansion, stop-words, rule-based suffix stripping |
| Both sentiment pipelines | URL/HTML/mention removal, punctuation/digit/emoji removal, negation marking (next 2 words, within a clause) |
| Sentiment features | TF-IDF: word 1-2 grams + character 3-5 grams |
| Language features | TF-IDF: character 1-3 grams |
| Model selection | 3-fold grid search (macro-F1) over Naive Bayes, Logistic Regression, Linear SVM; 80/20 stratified split |


## Datasets
Both are the Kaggle files named in the project brief:

Arabic: mohamedramadan2040/arabic-customer-reviews: data/Final_Data.csv , 40,046 rows, 3 classes.
columns 
review_description, rating (negative/neutral/positive).

English: mwallerphunware/imbd-movie-reviews-for-binary-sentimentanalysis: data/MovieReviewTrainingDatabase.csv , 25,000 rows, balanced.
columns 
sentiment (Positive/Negative) 



