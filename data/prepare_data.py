"""
Data preparation for Toxic Comment Classifier.

Dataset: Surge AI Toxicity Dataset (https://github.com/surge-ai/toxicity)
- 1,000 rows, 2 columns (text, is_toxic)
- Balanced: 501 toxic / 499 not-toxic
- Source: real social media comments (English), human-labeled
- License: open source (MIT, Surge AI)

Outputs:
- train.csv, val.csv, test.csv (70/15/15 stratified split)
- vocab.json (word -> index mapping built from training data only)
"""

import re
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter

RAW_PATH = "surge_toxicity.csv"
SEED = 42

TOKEN_RE = re.compile(r"[A-Za-z']+|[.,!?;]")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str):
    return TOKEN_RE.findall(text)


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df["is_toxic"].value_counts())

    df = df.rename(columns={"is_toxic": "label_str"})
    df["label"] = (df["label_str"].str.strip().str.lower() == "toxic").astype(int)
    df["text_clean"] = df["text"].apply(clean_text)
    df["tokens"] = df["text_clean"].apply(tokenize)
    df["n_tokens"] = df["tokens"].apply(len)

    print(f"\nToken length stats:\n{df['n_tokens'].describe()}")

    # 70/15/15 stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    print(f"\nSplit sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"  {name} label balance: {d['label'].value_counts().to_dict()}")

    # Build vocab from training tokens only (avoid leakage)
    counter = Counter()
    for toks in train_df["tokens"]:
        counter.update(toks)

    MIN_FREQ = 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.most_common():
        if freq >= MIN_FREQ:
            vocab[word] = len(vocab)

    print(f"\nVocab size: {len(vocab)}")

    train_df[["text_clean", "label"]].to_csv("train.csv", index=False)
    val_df[["text_clean", "label"]].to_csv("val.csv", index=False)
    test_df[["text_clean", "label"]].to_csv("test.csv", index=False)

    with open("vocab.json", "w") as f:
        json.dump(vocab, f)

    print("\nSaved train.csv, val.csv, test.csv, vocab.json")


if __name__ == "__main__":
    main()
