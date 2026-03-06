import re
from collections import Counter

CORPUS_TEXT = """
the cat sat on the mat the cat ate the rat
the dog chased the cat the dog barked at the rat
the bird flew over the tree the bird sang in the morning
the fish swam in the river the fish hid under the rock
the cat and the dog played in the garden
the tree stood near the river under the morning sky
animals live in forests rivers and mountains
birds sing in trees near rivers and lakes
dogs and cats are common pets that play in gardens
fish swim under rocks in clear rivers
"""


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(tokens: list[str], min_count: int = 1):
    counts = Counter(tokens)
    vocab = [w for w, c in counts.most_common() if c >= min_count]
    w2i = {w: i for i, w in enumerate(vocab)}
    i2w = {i: w for w, i in w2i.items()}
    return w2i, i2w, counts


def get_skipgram_pairs(token_ids: list[int], window: int = 2):
    pairs = []
    for i, center in enumerate(token_ids):
        left  = max(0, i - window)
        right = min(len(token_ids), i + window + 1)
        for j in range(left, right):
            if j != i:
                pairs.append((center, token_ids[j]))
    return pairs
