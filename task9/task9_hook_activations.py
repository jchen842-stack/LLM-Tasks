import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm

MODEL_NAME = "mistralai/Mistral-7B-v0.3"
ADAPTER_PATH = "/persistent/task8_results/final_adapter"
OUTPUT_DIR = "/persistent/task9_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load tokenizer
print(">> Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model in 4-bit (same as Task 8)
print(">> Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.pad_token_id = tokenizer.pad_token_id

# Load LoRA adapter
print(">> Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

# Hook the penultimate MLP layer (last transformer block's MLP)
print(">> Registering hook on penultimate MLP layer...")
activations = {}

def hook_fn(module, input, output):
    # output shape: [batch, seq_len, hidden_dim]
    # Take the last token (Mistral is causal)
    activations["mlp"] = output[:, -1, :].detach().cpu().float().numpy()

# Find the underlying base model (wrapped by PEFT)
base_model = model.base_model.model if hasattr(model, 'base_model') else model
target_layer = base_model.model.layers[-1].mlp
hook = target_layer.register_forward_hook(hook_fn)

# Load SNLI dev set
print(">> Loading SNLI dev set...")
ds = load_dataset("stanfordnlp/snli", split="validation")
ds = ds.filter(lambda x: x["label"] != -1)
print(f">> {len(ds)} examples")

# Run forward passes and collect activations
print(">> Extracting activations...")
all_activations = []
all_labels = []
all_premises = []
all_hypotheses = []

for ex in tqdm(ds):
    inputs = tokenizer(
        ex["premise"], ex["hypothesis"],
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    ).to(model.device)
    
    with torch.no_grad():
        model(**inputs)
    
    all_activations.append(activations["mlp"][0])
    all_labels.append(ex["label"])
    all_premises.append(ex["premise"])
    all_hypotheses.append(ex["hypothesis"])

hook.remove()

all_activations = np.array(all_activations)  # [N, hidden_dim]
print(f">> Activation matrix shape: {all_activations.shape}")

# Save
np.save(os.path.join(OUTPUT_DIR, "activations.npy"), all_activations)
np.save(os.path.join(OUTPUT_DIR, "labels.npy"), np.array(all_labels))
with open(os.path.join(OUTPUT_DIR, "premises.txt"), "w") as f:
    f.write("\n".join(all_premises))
with open(os.path.join(OUTPUT_DIR, "hypotheses.txt"), "w") as f:
    f.write("\n".join(all_hypotheses))

print(">> Done! Saved to", OUTPUT_DIR)
