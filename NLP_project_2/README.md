# Toxic Comment Classification (LSTM, Multi-Label)

A multi-label text classification project that uses an LSTM model to detect six types of toxic comments.

## Project Structure

```text
NLP_project_2/
├── train.py              # Full training pipeline
├── predict.py            # Classify new comments
├── data/
│   └── raw/               # Place train.csv here
├── outputs/               # Generated figures, models, and reports
└── src/
    ├── config.py          # Settings and random seed
    ├── data/              # Data loading and splitting
    ├── eda/               # Exploratory data analysis
    ├── preprocessing/     # Cleaning, vocabulary, padding, DataLoader
    ├── models/            # Embedding + LSTM
    ├── training/          # Loss functions and training loop
    ├── evaluation/        # Metrics, plots, and error analysis
    └── inference/         # Prediction utilities
```

## Dataset

The dataset used in this project is the **Jigsaw Toxic Comment Classification Challenge** from Kaggle.

- **Source:** [Kaggle – Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge)
- **Required file:** `train.csv`

Download the dataset from Kaggle and place `train.csv` in the specified directory before running the project.

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the training pipeline:

```bash
python train.py
```

Classify a new comment:

```bash
python predict.py "Thank you for your help"
```

You can override the default dataset path and number of epochs:

```bash
python train.py --data path/to/train.csv --epochs 3
```

## Test Results

| Label         | Support | Default (Precision / Recall / F1) | Tuned (Precision / Recall / F1) |
| ------------- | ------: | --------------------------------: | ------------------------------: |
| toxic         |   1,534 |          0.7677 / 0.8142 / 0.7903 |        0.8135 / 0.7790 / 0.7959 |
| severe_toxic  |     157 |          0.2584 / 0.9299 / 0.4044 |        0.4403 / 0.6815 / 0.5350 |
| obscene       |     847 |          0.7028 / 0.8878 / 0.7846 |        0.7993 / 0.8276 / 0.8132 |
| threat        |      48 |          0.2222 / 0.7500 / 0.3429 |        0.4821 / 0.5625 / 0.5192 |
| insult        |     781 |          0.5841 / 0.8668 / 0.6979 |        0.6875 / 0.7887 / 0.7346 |
| identity_hate |     138 |          0.2550 / 0.5507 / 0.3486 |        0.3086 / 0.3913 / 0.3450 |
| macro_avg     | 3,505\* |          0.4650 / 0.7999 / 0.5614 |        0.5886 / 0.6718 / 0.6238 |
| micro_avg     | 3,505\* |          0.6015 / 0.8377 / 0.7002 |        0.7266 / 0.7703 / 0.7478 |

### ROC-AUC and PR-AUC

| Label         | ROC-AUC | PR-AUC |
| ------------- | ------: | -----: |
| toxic         |  0.9747 | 0.8762 |
| severe_toxic  |  0.9901 | 0.5312 |
| obscene       |  0.9892 | 0.8877 |
| threat        |  0.9931 | 0.4495 |
| insult        |  0.9843 | 0.7808 |
| identity_hate |  0.9714 | 0.3004 |
| macro_avg     |  0.9838 | 0.6376 |

**f**or aggregate rows, support is the sum of positive labels across classes, not the number of comments. Micro-averaged ROC-AUC and PR-AUC are not reported.

## Computational Environment

The project automatically uses CUDA when available; otherwise, it falls back to CPU. Hardware includes an NVIDIA Quadro RTX 3000 GPU (6 GiB VRAM, driver 621.47).

## Discussion

### Strengths

- LSTMs capture word order and handle short phrases and negation.
- Supports multi-label classification with independent thresholds.

### Limitations

- Sequential processing can be slower than parallel architectures.
- Limited ability to understand long-range context, sarcasm, and obfuscated spelling.
- Embeddings learned from scratch may generalize poorly to unseen words.
- Potential bias against identity-related terms.
- Long comments may be truncated.
- Weighted and focal losses may produce poorly calibrated probabilities.
