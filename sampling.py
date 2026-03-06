import numpy as np
from collections import Counter


def build_neg_table(counts: Counter, w2i: dict, table_size: int = 100_000):
    freqs = np.array([counts[w] ** 0.75 for w in w2i])
    probs = freqs / freqs.sum()
    table = np.random.choice(len(w2i), size=table_size, p=probs)
    return table


def sample_negatives(table: np.ndarray, pos_idx: int, k: int) -> list[int]:
    negs = []
    while len(negs) < k:
        idx = table[np.random.randint(len(table))]
        if idx != pos_idx:
            negs.append(idx)
    return negs
