import numpy as np
from data import tokenize, build_vocab, get_skipgram_pairs
from model import Word2Vec
from sampling import build_neg_table, sample_negatives


def train(corpus: str,
          embed_dim: int   = 50,
          window:    int   = 2,
          neg_k:     int   = 5,
          epochs:    int   = 50,
          lr:        float = 0.025):

    tokens = tokenize(corpus)
    w2i, i2w, counts = build_vocab(tokens)
    V = len(w2i)
    token_ids = [w2i[t] for t in tokens]
    pairs = get_skipgram_pairs(token_ids, window)
    neg_table = build_neg_table(counts, w2i)

    print(f"Vocab size : {V}")
    print(f"Tokens     : {len(tokens)}")
    print(f"Training pairs (per epoch): {len(pairs)}")
    print(f"Embedding dim : {embed_dim}")
    print()

    model = Word2Vec(V, embed_dim)

    for epoch in range(1, epochs + 1):
        idx_order = np.random.permutation(len(pairs))
        total_loss = 0.0

        for idx in idx_order:
            center, context = pairs[idx]
            negs = sample_negatives(neg_table, context, neg_k)
            loss = model.train_pair(center, context, negs, lr)
            total_loss += loss

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | avg loss: {total_loss / len(pairs):.4f}")

    return model, w2i, i2w
