# Toxic Comment Classifier — BiLSTM + Attention (PyTorch)

A real-time NLP toxicity classifier with an attention-based explainability
layer, an active-learning queue for human-in-the-loop labeling, a FastAPI
serving layer, and a browser frontend. Built end-to-end (data → model →
training → evaluation → active learning → API → frontend) as a single
self-contained project.

## 1. Dataset

**Source**: [Surge AI Toxicity Dataset](https://github.com/surge-ai/toxicity)
(open source, English social media comments, human-labeled).

- **Size**: 1,000 rows, 2 columns (`text`, `is_toxic`)
- **Balance**: 501 toxic / 499 not toxic (near-perfectly balanced)
- **Domain**: Real social media comments — political discourse, gaming,
  general chat — more representative of modern moderation pipelines than
  the older Wikipedia-talk-page Jigsaw dataset.
- **Split**: 70/15/15 stratified → 700 train / 150 val / 150 test
- Vocab built from training set only (4,080 tokens, avoids val/test leakage)

`data/prepare_data.py` does cleaning (lowercasing, URL masking), tokenization
(regex word/punct tokenizer), the stratified split, and vocab construction.

## 2. Model

`data/model.py` — **BiLSTM + additive self-attention**, trained **from
scratch** (no pretrained embeddings/transformers — by design, to demonstrate
architecture-level understanding rather than `.from_pretrained()`):

- Embedding (64-dim, padding-aware) → BiLSTM (32 hidden units/direction) →
  masked additive attention over token states → 2-layer MLP classifier
- 288,386 parameters
- Attention weights are surfaced at inference time for per-token
  interpretability (used in the frontend to highlight influential words)

## 3. Training

`data/train.py`:
- BCEWithLogitsLoss, Adam (lr=8e-4, weight decay 1e-5), gradient clipping
- 60 epochs, batch size 16, `ReduceLROnPlateau` scheduler
- Best checkpoint selected by validation F1
- **Wall-clock time: ~34 seconds on CPU**

### Training curve (selected epochs)

| Epoch | Train Loss | Val Loss | Val Acc | Val F1 |
|-------|-----------|----------|---------|--------|
| 1     | 0.695     | 0.693    | 0.500   | 0.667  |
| 4     | 0.646     | 0.624    | 0.687   | 0.719  |
| 7     | 0.443     | 0.588    | 0.720   | 0.738  |
| **18**| **0.115** | **0.846**| **0.780**| **0.779** ← best |
| 30    | 0.092     | 1.003    | 0.727   | 0.713  |
| 60    | 0.064     | 1.009    | 0.740   | 0.731  |

Clear overfitting after ~epoch 20 (train loss keeps dropping, val loss climbs)
— expected with only 700 training examples. This is documented honestly
rather than cherry-picked.

## 4. Evaluation (held-out test set, n=150)

`data/evaluate.py`:

| Metric    | Value |
|-----------|-------|
| Accuracy  | 0.740 |
| Precision | 0.743 |
| Recall    | 0.733 |
| F1        | 0.738 |
| ROC-AUC   | 0.825 |

Confusion matrix `[[TN, FP], [FN, TP]]`: `[[56, 19], [20, 55]]`

Roughly balanced error profile (19 false positives vs 20 false negatives) —
no systematic bias toward over- or under-flagging on this split.

## 5. Active Learning (uncertainty sampling)

`data/active_learning.py` treats the val+test split (300 examples) as an
unlabeled pool and ranks every example by predictive entropy
`H(p) = -p·log(p) - (1-p)·log(1-p)`. The top-10 highest-entropy examples are
written to `active_learning_queue.json` — these are the samples a human
labeling team should prioritize, since the model is least confident about
them (e.g. sarcasm, political invective, ambiguous slang).

## 6. API

`api/main.py` — FastAPI server:

- `POST /predict` — `{"text": "..."}` → toxicity probability, label,
  per-token attention weights
- `GET /uncertain` — returns the active-learning queue
- `GET /health` — model/checkpoint metadata

```bash
pip install -r requirements.txt
cd api
uvicorn main:app --reload --port 8000
```

## 7. Frontend

`frontend/index.html` — single-file demo (Chart.js via CDN). Open it in a
browser while the API is running (`http://localhost:8000`). It shows:
- A live toxicity probability bar chart
- Token-level attention highlighting (darker = more influential)

## 8. Full pipeline (reproduce from scratch)

```bash
cd data
python3 prepare_data.py     # → train/val/test.csv, vocab.json
python3 train.py            # → model.pt, training_history.json (~35s on CPU)
python3 evaluate.py         # → eval_report.json
python3 active_learning.py  # → active_learning_queue.json

cd ../api
uvicorn main:app --reload --port 8000
# open ../frontend/index.html in a browser
```

## 9. Limitations & next steps

- **Dataset size (1,000 rows)** is the binding constraint — the model
  overfits past epoch ~20. Next step: combine with the full 159,571-row
  Jigsaw dataset (the pipeline's `prepare_data.py` is schema-agnostic and
  would need only a column rename to scale up).
- Single binary label (toxic/not toxic) — Jigsaw's 6-label multi-label
  setup (severe_toxic, obscene, threat, insult, identity_hate) is a
  straightforward extension: change the final layer to 6 sigmoid outputs
  and use multi-label BCE.
- From-scratch embeddings vs. pretrained (GloVe/BERT): a fine-tuned
  DistilBERT would likely lift F1 by 10-15 points but was deliberately
  avoided here to keep the pipeline dependency-light and demonstrate
  architecture fundamentals.
- Active learning is currently a one-shot ranking; a production loop would
  retrain on newly labeled high-entropy examples and track F1 over
  iterations (classic AL learning curve).
