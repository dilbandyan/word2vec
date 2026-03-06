import numpy as np
from model import Word2Vec


def most_similar(word: str, model: Word2Vec, w2i: dict, i2w: dict, top_n: int = 5):
    if word not in w2i:
        return f"'{word}' not in vocabulary"

    E = model.get_embeddings()
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    E_norm = E / norms

    vec = E_norm[w2i[word]]
    scores = E_norm @ vec

    scores[w2i[word]] = -1
    top_ids = np.argsort(scores)[::-1][:top_n]
    return [(i2w[i], round(float(scores[i]), 4)) for i in top_ids]
