from collections import Counter

import torch

PAD, UNK = "<pad>", "<unk>"


def build_vocab(token_lists, max_size: int, min_freq: int) -> dict:
    counter = Counter(token for tokens in token_lists for token in tokens)
    words = [w for w, c in counter.most_common(max_size - 2) if c >= min_freq]
    return {word: i for i, word in enumerate([PAD, UNK, *words])}


def encode(token_lists, vocab: dict, max_len: int):
    ids = torch.zeros((len(token_lists), max_len), dtype=torch.long)
    lengths = torch.ones(len(token_lists), dtype=torch.long)
    for row, tokens in enumerate(token_lists):
        seq = [vocab.get(t, vocab[UNK]) for t in tokens[:max_len]] or [vocab[UNK]]
        ids[row, :len(seq)] = torch.tensor(seq)
        lengths[row] = len(seq)
    return ids, lengths
