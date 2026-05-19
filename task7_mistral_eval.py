"""Evaluate Mistral (via Ollama) on the SNLI dev set."""
import json
import random
import requests
import pandas as pd
from tqdm import tqdm
from pathlib import Path

# ---- Config ----
DATA_PATH   = "data/snli_1.0/snli_1.0_dev.jsonl"
OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL       = "mistral"
N_SAMPLES   = 1000
SEED        = 42
OUTPUT_CSV  = "data/analysis/preds/mistral_snli_1.0_dev.csv"

PROMPT = """You are a Natural Language Inference classifier. Given a premise and a hypothesis, decide if the hypothesis is entailed by, contradicted by, or neutral with respect to the premise. Respond with EXACTLY ONE WORD: entailment, neutral, or contradiction. Do not include any other text, punctuation, or explanation.

Premise: {premise}
Hypothesis: {hypothesis}
Answer:"""

def load_snli(path):
    pairs = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            if ex["gold_label"] in ("entailment", "neutral", "contradiction"):
                pairs.append((ex["sentence1"], ex["sentence2"], ex["gold_label"]))
    return pairs

def parse_response(text):
    text = text.lower().strip()
    found = {}
    for label in ("entailment", "neutral", "contradiction"):
        idx = text.find(label)
        if idx != -1:
            found[label] = idx
    if not found:
        return "UNKNOWN"
    return min(found, key=found.get)

def query(premise, hypothesis):
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": PROMPT.format(premise=premise, hypothesis=hypothesis),
        "stream": False,
        "options": {"temperature": 0.0},
    }, timeout=120)
    r.raise_for_status()
    return r.json()["response"]

def main():
    print(f"Loading SNLI from {DATA_PATH}")
    all_pairs = load_snli(DATA_PATH)
    print(f"  Loaded {len(all_pairs)} valid examples")

    random.seed(SEED)
    sample = random.sample(all_pairs, N_SAMPLES)
    print(f"  Sampling {N_SAMPLES} examples with seed={SEED}")

    results = []
    for premise, hypothesis, gt in tqdm(sample, desc="Querying Mistral"):
        try:
            raw = query(premise, hypothesis)
        except Exception as e:
            raw = f"ERROR: {e}"
        pred = parse_response(raw)
        results.append({
            "gt":      gt,
            "pred":    pred,
            "correct": pred == gt,
            "raw":     raw[:200],
        })

    df = pd.DataFrame(results)
    valid = df[df["pred"] != "UNKNOWN"]
    acc      = valid["correct"].mean() if len(valid) else 0.0
    unk_rate = (df["pred"] == "UNKNOWN").mean()
    acc_all  = df["correct"].mean()

    print()
    print(f"Mistral accuracy on SNLI dev (n={N_SAMPLES}, seed={SEED}):")
    print(f"  Accuracy (UNKNOWN excluded): {acc:.4f}")
    print(f"  Accuracy (UNKNOWN as wrong): {acc_all:.4f}")
    print(f"  Parsing-failure rate:        {unk_rate:.2%}")

    Path("data/analysis/preds").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  Predictions saved to:        {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
