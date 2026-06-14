"""
Train BiLSTMAttentionClassifier on the toxicity dataset.

Usage: python3 train.py
Outputs: model.pt (best checkpoint by val F1), training_history.json
"""

import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from model import BiLSTMAttentionClassifier, ToxicDataset, load_vocab

SEED = 42
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 60
BATCH_SIZE = 16
LR = 8e-4


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * ids.size(0)
            preds = (torch.sigmoid(logits) > 0.5).long().cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().long().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return avg_loss, acc, f1


def main():
    vocab = load_vocab("vocab.json")
    print(f"Vocab size: {len(vocab)} | Device: {DEVICE}")

    train_ds = ToxicDataset("train.csv", vocab)
    val_ds = ToxicDataset("val.csv", vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = BiLSTMAttentionClassifier(vocab_size=len(vocab)).to(DEVICE)
    print(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_f1 = -1.0
    best_val_loss = float("inf")
    history = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for ids, lengths, labels in train_loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * ids.size(0)

        train_loss = total_loss / len(train_ds)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion)
        scheduler.step(val_f1)

        print(
            f"Epoch {epoch:2d}/{EPOCHS} | train_loss {train_loss:.4f} | "
            f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}"
        )

        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1}
        )

        if val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_val_loss):
            best_f1 = val_f1
            best_val_loss = val_loss
            torch.save(
                {"model_state": model.state_dict(), "vocab_size": len(vocab), "val_f1": val_f1, "val_loss": val_loss, "epoch": epoch},
                "model.pt",
            )

    elapsed = time.time() - start
    print(f"\nTraining complete in {elapsed:.1f}s. Best val F1: {best_f1:.4f}")

    with open("training_history.json", "w") as f:
        json.dump({"history": history, "elapsed_seconds": elapsed, "n_params": n_params, "best_val_f1": best_f1}, f, indent=2)


if __name__ == "__main__":
    main()
