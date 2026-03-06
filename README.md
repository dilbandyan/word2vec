# Word2Vec — Pure NumPy

Skip-Gram with Negative Sampling implemented from scratch using only NumPy. No PyTorch, no TensorFlow.

## Run

```bash
pip install numpy
python main.py
```

Trains the model and saves word vectors to `embeddings.txt`.

## Files

| File | Purpose |
|------|---------|
| `data.py` | Corpus, tokenizer, vocab builder, skip-gram pairs |
| `sampling.py` | Negative sampling table and sampler |
| `model.py` | Word2Vec class with forward pass and SGD update |
| `train.py` | Training loop |
| `evaluate.py` | Cosine similarity helper |
| `main.py` | Entry point |

## How it works

**Skip-Gram** — for each word in the corpus, pair it with every word in a ±window and train the model to predict context from center.

**Negative Sampling** — instead of softmax over the full vocabulary, each real (center, context) pair is trained alongside k random negative words. The model learns to score real pairs high and fake pairs low.

**Loss:**
```
L = log σ(v_context · u_center) + Σ log σ(−v_neg · u_center)
```

Parameters are updated with plain SGD after every pair.

## Output

`embeddings.txt` is saved after training in the word2vec text format:
```
<vocab_size> <embed_dim>
cat  0.123 -0.456 0.789 ...
dog  0.456 -0.567 0.678 ...
```
