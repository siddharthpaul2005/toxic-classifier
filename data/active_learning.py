"""
Active learning component: uncertainty sampling.

Simulates a human-in-the-loop labeling queue. We treat the val+test split
as an "unlabeled pool" (ignoring true labels at inference time), score
every sample's predictive entropy, and surface the top-K most uncertain
samples -- these are the examples a labeling team should prioritize next,
since the model is least confident about them.

Outputs: active_learning_queue.json
"""

import json
import torch
import pandas as pd
from torch.utils.data import DataLoader

from model import BiLSTMAttentionClassifier, ToxicDataset, load_vocab

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 10


def entropy(p):
    eps = 1e-9
    return -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))


def main():
    vocab = load_vocab("vocab.json")
    ckpt = torch.load("model.pt", map_location=DEVICE)

    model = BiLSTMAttentionClassifier(vocab_size=ckpt["vocab_size"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Pool = val + test, treated as unlabeled
    val_ds = ToxicDataset("val.csv", vocab)
    test_ds = ToxicDataset("test.csv", vocab)

    pool_texts = val_ds.texts + test_ds.texts
    pool_true_labels = val_ds.labels + test_ds.labels
    pool_ds = val_ds  # reuse encode()

    results = []
    with torch.no_grad():
        for text, true_label in zip(pool_texts, pool_true_labels):
            ids, length = pool_ds.encode(text)
            ids = ids.unsqueeze(0).to(DEVICE)
            logits = model(ids, [length])
            prob = torch.sigmoid(logits)[0]
            ent = entropy(prob).item()
            results.append(
                {
                    "text": text[:200],
                    "prob_toxic": round(prob.item(), 4),
                    "entropy": round(ent, 4),
                    "true_label_for_eval_only": true_label,
                }
            )

    # Sort by entropy descending -> most uncertain first
    results.sort(key=lambda r: r["entropy"], reverse=True)
    queue = results[:TOP_K]

    print(f"Pool size: {len(results)}")
    print(f"Top {TOP_K} most uncertain samples (prioritize for human labeling):\n")
    for i, r in enumerate(queue, 1):
        print(f"{i:2d}. entropy={r['entropy']:.4f}  prob_toxic={r['prob_toxic']:.3f}  text={r['text'][:80]}")

    with open("active_learning_queue.json", "w") as f:
        json.dump({"pool_size": len(results), "top_k": TOP_K, "queue": queue}, f, indent=2)

    print("\nSaved active_learning_queue.json")


if __name__ == "__main__":
    main()
