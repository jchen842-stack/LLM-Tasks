"""
Task 8: Fine-tune Mistral-7B on SNLI as a 3-way sequence classifier (LoRA).

Transforms a causal/token-prediction LLM into an NLI classifier by:
  - loading the model with AutoModelForSequenceClassification (fresh 3-way head)
  - adapting the backbone with LoRA (PEFT), training the head at full rank
  - training/evaluating on SNLI (entailment / neutral / contradiction)

Run from inside the Nautilus pod (GPU required):
    export HF_TOKEN=hf_your_token_here   # for the gated Mistral download
    python task8_finetune_mistral.py

Outputs (written next to this script):
    task8_results/                 -> trainer checkpoints + final adapter
    task8_mistral_ft_accuracy.txt  -> final dev accuracy (the headline number)
    task8_mistral_ft_report.txt    -> per-class precision/recall/F1 + confusion matrix
"""

import os
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
MODEL_NAME = "mistralai/Mistral-7B-v0.3"   # swap to "Qwen/Qwen2.5-7B" if ungated desired
MAX_LEN = 128                               # SNLI sentences are short; 128 is plenty
TRAIN_SIZE = 50_000                         # subset of SNLI train for a fast, strong run
EVAL_SIZE = 1_000                           # SAME 1000-size as Task 7 -> fair comparison
SEED = 42
OUTPUT_DIR = "task8_results"

# SNLI integer labels -> names. NOTE: this is the compexp/SNLI convention used in Task 7.
ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# ----------------------------------------------------------------------
# 1. Data: load SNLI, drop unlabeled (-1) rows
# ----------------------------------------------------------------------
print(">> Loading SNLI...")
raw = load_dataset("snli")
raw = raw.filter(lambda ex: ex["label"] != -1)   # ~785 dev rows are unlabeled

train_ds = raw["train"].shuffle(seed=SEED).select(range(TRAIN_SIZE))
eval_ds = raw["validation"].shuffle(seed=SEED).select(range(EVAL_SIZE))
print(f">> train={len(train_ds)}  eval={len(eval_ds)}")

# ----------------------------------------------------------------------
# 2. Tokenizer: causal LMs have no pad token -> reuse EOS as pad
# ----------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    # Pass premise + hypothesis as a sentence PAIR so the tokenizer
    # inserts the proper separator between them.
    return tokenizer(
        batch["premise"],
        batch["hypothesis"],
        truncation=True,
        max_length=MAX_LEN,
    )

train_tok = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)
eval_tok = eval_ds.map(tokenize, batched=True, remove_columns=eval_ds.column_names)

# .map dropped the label column (it wasn't produced by tokenize); add it back
train_tok = train_tok.add_column("labels", train_ds["label"])
eval_tok = eval_tok.add_column("labels", eval_ds["label"])

collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ----------------------------------------------------------------------
# 3. Model: classification head on top of Mistral, then wrap with LoRA
# ----------------------------------------------------------------------
print(">> Loading model with a 3-way classification head...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    torch_dtype=torch.bfloat16,
)
# Causal LMs need the pad id set on the model config too, or batching errors out.
model.config.pad_token_id = tokenizer.pad_token_id

lora_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS,            # sequence-classification LoRA
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    # Train the fresh classification head at full rank (not just the LoRA deltas).
    modules_to_save=["score"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()         # should be well under ~1% of 7B

# ----------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds)}

# ----------------------------------------------------------------------
# 5. Train
# ----------------------------------------------------------------------
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,                    # 1 epoch over 50k is enough to beat Bowman
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,         # effective batch size 16
    learning_rate=2e-4,                    # LoRA tolerates a higher LR than full FT
    bf16=True,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    data_collator=collator,
    compute_metrics=compute_metrics,
)

print(">> Training...")
trainer.train()

# ----------------------------------------------------------------------
# 6. Final evaluation + save artifacts
# ----------------------------------------------------------------------
print(">> Final evaluation...")
metrics = trainer.evaluate()
acc = metrics["eval_accuracy"]
print(f">> Fine-tuned Mistral SNLI dev accuracy: {acc:.4f}")

# Detailed report for the writeup
pred_out = trainer.predict(eval_tok)
y_pred = np.argmax(pred_out.predictions, axis=-1)
y_true = pred_out.label_ids
label_names = [ID2LABEL[i] for i in range(3)]

with open("task8_mistral_ft_accuracy.txt", "w") as f:
    f.write(f"model: {MODEL_NAME} (LoRA fine-tune)\n")
    f.write(f"train_size: {TRAIN_SIZE}  eval_size: {EVAL_SIZE}  seed: {SEED}\n")
    f.write(f"SNLI dev accuracy: {acc:.4f}\n")

with open("task8_mistral_ft_report.txt", "w") as f:
    f.write(classification_report(y_true, y_pred, target_names=label_names))
    f.write("\n\nConfusion matrix (rows=true, cols=pred), order "
            f"{label_names}:\n")
    f.write(np.array2string(confusion_matrix(y_true, y_pred)))

# Save the LoRA adapter (small) for reproducibility
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
print(">> Done. Wrote accuracy + report files and saved adapter.")
