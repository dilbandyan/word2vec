import numpy as np
from data import CORPUS_TEXT
from train import train
from evaluate import most_similar

np.random.seed(42)

if __name__ == "__main__":
    model, w2i, i2w = train(
        CORPUS_TEXT,
        embed_dim = 20,
        window    = 2,
        neg_k     = 5,
        epochs    = 100,
        lr        = 0.05,
    )

    print("\n── Nearest neighbours ──")
    for query in ["cat", "dog", "river", "tree", "bird"]:
        neighbours = most_similar(query, model, w2i, i2w, top_n=4)
        print(f"  {query:8s} → {neighbours}")

    E = model.get_embeddings()
    with open("embeddings.txt", "w") as f:
        f.write(f"{len(w2i)} {E.shape[1]}\n")
        for word, idx in w2i.items():
            vec_str = " ".join(f"{v:.6f}" for v in E[idx])
            f.write(f"{word} {vec_str}\n")
    print("\nEmbeddings saved to embeddings.txt")
