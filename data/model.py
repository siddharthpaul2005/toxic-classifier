"""
Model architecture: BiLSTM + Self-Attention for binary toxicity classification.

Why this architecture (not a Transformer fine-tune)?
- Trains from scratch in <2 minutes on CPU with a 700-row training set
- Demonstrates understanding of RNN/attention fundamentals rather than
  just calling .from_pretrained()
- Attention weights give per-token interpretability for free (used in
  the API to highlight which words drove the toxicity score)
"""

import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset

MAX_LEN = 64


class ToxicDataset(Dataset):
    def __init__(self, csv_path, vocab):
        import pandas as pd
        import re

        self.vocab = vocab
        self.token_re = re.compile(r"[A-Za-z']+|[.,!?;]")
        df = pd.read_csv(csv_path)
        self.texts = df["text_clean"].tolist()
        self.labels = df["label"].tolist()

    def encode(self, text):
        tokens = self.token_re.findall(text.lower())[:MAX_LEN]
        ids = [self.vocab.get(t, self.vocab["<unk>"]) for t in tokens]
        length = len(ids)
        if length < MAX_LEN:
            ids = ids + [self.vocab["<pad>"]] * (MAX_LEN - length)
        return torch.tensor(ids, dtype=torch.long), length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids, length = self.encode(self.texts[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return ids, length, label


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=32, num_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2

        # Additive attention over LSTM outputs
        self.attn = nn.Linear(lstm_out_dim, 1)

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, lengths, return_attention=False):
        # x: (batch, seq_len)
        mask = (x != 0).float()  # (batch, seq_len)

        embedded = self.embed_dropout(self.embedding(x))  # (batch, seq_len, embed_dim)

        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden*2)

        # attention scores, masked
        scores = self.attn(lstm_out).squeeze(-1)  # (batch, seq_len)
        scores = scores.masked_fill(mask == 0, float("-1e9"))
        attn_weights = torch.softmax(scores, dim=1)  # (batch, seq_len)

        context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)  # (batch, hidden*2)

        logits = self.classifier(context).squeeze(-1)  # (batch,)

        if return_attention:
            return logits, attn_weights
        return logits


def load_vocab(path="vocab.json"):
    with open(path) as f:
        return json.load(f)
