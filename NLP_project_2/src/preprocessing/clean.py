import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
USER_RE = re.compile(r"\[\[user[^\]]*\]\]")
CONTRACTIONS = [(r"won't", "will not"), (r"can't", "can not"), (r"n't\b", " not"),
                (r"'re\b", " are"), (r"'m\b", " am"), (r"'ll\b", " will"),
                (r"'ve\b", " have")]


def clean_text(text: str) -> str:
    text = text.lower().replace("’", "'")
    for regex in (URL_RE, IP_RE, USER_RE):
        text = regex.sub(" ", text)
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"([!?])", r" \1 ", text)
    text = re.sub(r"[^a-z!?\s]", " ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list:
    return clean_text(text).split()
