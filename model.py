import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))


class Word2Vec:
    def __init__(self, vocab_size: int, embed_dim: int = 50):
        scale = 0.01
        self.W_in  = np.random.randn(vocab_size, embed_dim) * scale
        self.W_out = np.random.randn(vocab_size, embed_dim) * scale

    def train_pair(self, center: int, context: int,
                   neg_samples: list[int], lr: float) -> float:
        u = self.W_in[center]
        v_pos = self.W_out[context]
        V_neg = self.W_out[neg_samples]

        pos_score = sigmoid(v_pos @ u)
        neg_scores = sigmoid(-(V_neg @ u))

        loss = -(np.log(pos_score + 1e-9) + np.log(neg_scores + 1e-9).sum())

        grad_u = (pos_score - 1) * v_pos + ((1 - neg_scores)[:, None] * V_neg).sum(axis=0)
        grad_v_pos = (pos_score - 1) * u
        grad_V_neg = (1 - neg_scores)[:, None] * u

        self.W_in[center]       -= lr * grad_u
        self.W_out[context]     -= lr * grad_v_pos
        self.W_out[neg_samples] -= lr * grad_V_neg

        return loss

    def get_embeddings(self) -> np.ndarray:
        return self.W_in
