"""
Evaluate the trained model on the held-out test set.
Outputs: eval_report.json (metrics + confusion matrix + sample errors)
"""

import json
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

from model import BiLSTMAttentionClassifier, ToxicDataset, load_vocab

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    vocab = load_vocab("vocab.json")
    ckpt = torch.load("model.pt", map_location=DEVICE)

    model = BiLSTMAttentionClassifier(vocab_size=ckpt["vocab_size"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_ds = ToxicDataset("test.csv", vocab)
    test_loader = DataLoader(test_ds, batch_size=32)

    all_probs, all_preds, all_labels, all_texts = [], [], [], []
    with torch.no_grad():
        for ids, lengths, labels in test_loader:
            ids = ids.to(DEVICE)
            logits = model(ids, lengths)
            probs = torch.sigmoid(logits).cpu().tolist()
            preds = [1 if p > 0.5 else 0 for p in probs]
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.long().tolist())

    all_texts = test_ds.texts

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    print(f"Test set size: {len(all_labels)}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {cm}")

    # Collect a few misclassified examples for the report
    errors = []
    for text, true, pred, prob in zip(all_texts, all_labels, all_preds, all_probs):
        if true != pred:
            errors.append({"text": text[:200], "true": true, "pred": pred, "prob_toxic": round(prob, 3)})
    errors = errors[:10]

    report = {
        "test_size": len(all_labels),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": {"format": "[[TN, FP], [FN, TP]]", "matrix": cm},
        "best_val_f1": ckpt["val_f1"],
        "sample_errors": errors,
    }

    with open("eval_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved eval_report.json ({len(errors)} sample errors included)")


if __name__ == "__main__":
    main()
