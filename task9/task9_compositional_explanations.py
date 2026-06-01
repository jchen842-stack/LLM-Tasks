"""
Compositional explanations for Mistral MLP neurons (Task 9).
Adapted from Mu & Andreas 2020 (compexp) for our fine-tuned Mistral 7B.
"""
import os
import numpy as np
from collections import Counter
from tqdm import tqdm
import csv

DATA_DIR = "/persistent/task9_results"
OUTPUT_CSV = os.path.join(DATA_DIR, "mistral_neuron_explanations.csv")
NUM_NEURONS_TO_EXPLAIN = 25       # at least 20 required
ALPHA_PCT = 80                    # percentile threshold for neuron firing
MIN_ACTS = 50                     # minimum activations needed
N_TOP_TOKENS = 200                # how many premise/hypothesis tokens to consider
BEAM_SIZE = 5
MAX_FORMULA_LENGTH = 3            # paper uses 5; smaller = faster

LABEL_NAMES = {0: "entailment", 1: "neutral", 2: "contradiction"}

# ----------- Load activations + data -----------
print(">> Loading data...")
acts = np.load(os.path.join(DATA_DIR, "activations.npy"))           # [N, 4096]
labels = np.load(os.path.join(DATA_DIR, "labels.npy"))              # [N]
with open(os.path.join(DATA_DIR, "premises.txt")) as f:
    premises = [l.strip() for l in f]
with open(os.path.join(DATA_DIR, "hypotheses.txt")) as f:
    hypotheses = [l.strip() for l in f]

N, D = acts.shape
print(f">> {N} examples, {D} neurons")

# ----------- Build concept masks -----------
print(">> Building concepts...")
concepts = {}  # name -> bool array [N]

# Label concepts
for lbl, name in LABEL_NAMES.items():
    concepts[f"label:{name}"] = (labels == lbl)

# Top-K most common tokens in premises and hypotheses
def tokenize(s):
    return s.lower().split()

prem_tok_counter = Counter()
hyp_tok_counter = Counter()
for p, h in zip(premises, hypotheses):
    prem_tok_counter.update(tokenize(p))
    hyp_tok_counter.update(tokenize(h))

top_prem = [t for t, _ in prem_tok_counter.most_common(N_TOP_TOKENS)]
top_hyp = [t for t, _ in hyp_tok_counter.most_common(N_TOP_TOKENS)]

for tok in top_prem:
    mask = np.array([tok in tokenize(p) for p in premises])
    if mask.sum() > MIN_ACTS:
        concepts[f"pre:tok:{tok}"] = mask
for tok in top_hyp:
    mask = np.array([tok in tokenize(h) for h in hypotheses])
    if mask.sum() > MIN_ACTS:
        concepts[f"hyp:tok:{tok}"] = mask

concept_names = list(concepts.keys())
concept_masks = np.stack([concepts[n] for n in concept_names])  # [C, N]
print(f">> {len(concept_names)} concepts built")

# ----------- IoU helper -----------
def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return inter / union

# ----------- Beam search for compositional explanation -----------
def explain_neuron(neuron_mask, concept_masks, concept_names, beam_size, max_len):
    """Greedy beam search over AND/OR/NOT combinations."""
    # Start with all length-1 atoms
    candidates = []
    for i, c_mask in enumerate(concept_masks):
        for negate in [False, True]:
            mask = ~c_mask if negate else c_mask
            name = f"NOT({concept_names[i]})" if negate else concept_names[i]
            score = iou(neuron_mask, mask)
            candidates.append((score, name, mask))
    candidates.sort(reverse=True, key=lambda x: x[0])
    beam = candidates[:beam_size]
    
    best = beam[0]
    
    # Compose by AND/OR with atoms
    for length in range(2, max_len + 1):
        new_beam = []
        for score, name, mask in beam:
            for i, c_mask in enumerate(concept_masks):
                # AND
                new_mask = np.logical_and(mask, c_mask)
                new_score = iou(neuron_mask, new_mask)
                new_beam.append((new_score, f"({name} AND {concept_names[i]})", new_mask))
                # OR
                new_mask = np.logical_or(mask, c_mask)
                new_score = iou(neuron_mask, new_mask)
                new_beam.append((new_score, f"({name} OR {concept_names[i]})", new_mask))
        new_beam.sort(reverse=True, key=lambda x: x[0])
        beam = new_beam[:beam_size]
        if beam[0][0] > best[0]:
            best = beam[0]
    
    return best  # (score, name, mask)

# ----------- Run on selected neurons -----------
print(f">> Explaining {NUM_NEURONS_TO_EXPLAIN} neurons...")

# Pick neurons by variance (most "interesting")
neuron_variance = acts.var(axis=0)
top_neurons = np.argsort(neuron_variance)[::-1][:NUM_NEURONS_TO_EXPLAIN]

results = []
for n_idx in tqdm(top_neurons):
    n_acts = acts[:, n_idx]
    threshold = np.percentile(n_acts, ALPHA_PCT)
    neuron_mask = n_acts > threshold
    if neuron_mask.sum() < MIN_ACTS:
        continue
    score, name, mask = explain_neuron(
        neuron_mask, concept_masks, concept_names, BEAM_SIZE, MAX_FORMULA_LENGTH
    )
    # Compute weight-toward-each-class (mean activation per class for firing examples)
    w = {}
    for lbl, lname in LABEL_NAMES.items():
        cls_mask = (labels == lbl) & neuron_mask
        w[lname] = float(n_acts[cls_mask].mean()) if cls_mask.sum() > 0 else 0.0
    
    feature_length = name.count(" AND ") + name.count(" OR ") + 1
    category = name.split(":")[0] if ":" in name else "compound"
    results.append({
        "neuron": int(n_idx),
        "feature": name,
        "category": category,
        "iou": round(score, 6),
        "feature_length": feature_length,
        "w_entail": round(w["entailment"], 6),
        "w_neutral": round(w["neutral"], 6),
        "w_contra": round(w["contradiction"], 6),
    })

# ----------- Save CSV -----------
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f">> Saved to {OUTPUT_CSV}")
print(">> Top 5 results:")
for r in sorted(results, key=lambda x: -x["iou"])[:5]:
    print(f"   neuron {r['neuron']}: IoU={r['iou']:.4f}  {r['feature']}")
