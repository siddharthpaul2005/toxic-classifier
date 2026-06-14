"""
FastAPI server for the Toxic Comment Classifier.

Run: uvicorn main:app --reload --port 8000
Then open frontend/index.html in a browser (it calls http://localhost:8000).
"""

import json
import re
import sys
import os

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "data"))
from model import BiLSTMAttentionClassifier  # noqa: E402

DEVICE = torch.device("cpu")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TOKEN_RE = re.compile(r"[A-Za-z']+|[.,!?;]")
MAX_LEN = 64

app = FastAPI(title="Toxic Comment Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load vocab + model at startup
with open(os.path.join(DATA_DIR, "vocab.json")) as f:
    VOCAB = json.load(f)

ckpt = torch.load(os.path.join(DATA_DIR, "model.pt"), map_location=DEVICE)
MODEL = BiLSTMAttentionClassifier(vocab_size=ckpt["vocab_size"]).to(DEVICE)
MODEL.load_state_dict(ckpt["model_state"])
MODEL.eval()


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    text: str
    toxic_probability: float
    label: str
    tokens: list[str]
    attention_weights: list[float]


def encode(text: str):
    tokens = TOKEN_RE.findall(text.lower())[:MAX_LEN]
    ids = [VOCAB.get(t, VOCAB["<unk>"]) for t in tokens]
    length = len(ids)
    padded = ids + [VOCAB["<pad>"]] * (MAX_LEN - length)
    return torch.tensor([padded], dtype=torch.long), [length], tokens


@app.get("/")
def root():
    return {
        "status": "ok",
        "model": "BiLSTM + Attention (PyTorch, trained from scratch)",
        "endpoints": ["/predict", "/uncertain", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "healthy", "vocab_size": ckpt["vocab_size"], "best_val_f1": ckpt["val_f1"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    ids, lengths, tokens = encode(req.text)
    with torch.no_grad():
        logits, attn = MODEL(ids, lengths, return_attention=True)
        prob = torch.sigmoid(logits).item()

    attn_weights = attn[0, : len(tokens)].tolist()

    return PredictResponse(
        text=req.text,
        toxic_probability=round(prob, 4),
        label="toxic" if prob > 0.5 else "not toxic",
        tokens=tokens,
        attention_weights=[round(w, 4) for w in attn_weights],
    )


@app.get("/uncertain")
def uncertain():
    """Returns the active-learning queue: samples the model is least confident about."""
    path = os.path.join(DATA_DIR, "active_learning_queue.json")
    if not os.path.exists(path):
        return {"error": "active_learning_queue.json not found. Run active_learning.py first."}
    with open(path) as f:
        return json.load(f)
