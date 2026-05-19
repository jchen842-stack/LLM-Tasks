# Task 7: Open LLMs on NLI

This task compares two models on the Stanford Natural Language Inference (SNLI) task: the small purpose-trained Bowman LSTM from Tasks 2 and 4, and the open large language model Mistral 7B (from Task 6).

## Results

| Model | Accuracy | Dataset | Notes |
|---|---|---|---|
| **Bowman LSTM** | **0.775** | SNLI dev (9,842 examples) | Reference baseline; loaded from `models/bowman_snli/6.pth` |
| **Mistral 7B (zero-shot)** | **0.607** | SNLI dev (1,000 sampled, seed=42) | Run locally via Ollama, temperature=0 |

The 17-percentage-point gap shows that for a narrow, well-defined classification task, a small model trained directly on the task data still beats a much larger general-purpose LLM used zero-shot.

## Per-class accuracy (Mistral)

| True label | Accuracy | Sample size |
|---|---|---|
| entailment | 0.961 | 335 |
| neutral | 0.545 | 325 |
| contradiction | 0.318 | 340 |

### Confusion matrix (rows = ground truth, columns = prediction)

|              | contradiction | entailment | neutral | total |
|---           |---|---|---|---|
| contradiction|  108 |   4 | 228 | 340 |
| entailment   |    5 | 322 |   8 | 335 |
| neutral      |   22 | 126 | 177 | 325 |
| **predicted total** | **135** | **452** | **413** | 1000 |

Mistral predicts "contradiction" only 135 times across the 1,000-example sample, even though the true answer is "contradiction" 340 times. The bulk of its contradiction-class errors (228 out of 232) are misclassified as "neutral", revealing a clear hedging bias: the model is reluctant to assert outright contradiction and prefers the softer "neutral" label. This is a known behavior of instruction-tuned LLMs in zero-shot settings.

## Problems faced and solutions adopted

The task description warned that evaluating an LLM on NLI may require custom evaluation functions or output-format constraints. Several practical issues surfaced and were resolved as follows.

1. **CPU/GPU checkpoint mismatch.** The Bowman checkpoint was saved on a Nautilus GPU pod, but evaluation was run locally on a CPU-only Mac. Loading it raised `RuntimeError: Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False`. Solution: patched `code/snli_eval.py` to pass `map_location="cpu"` to `torch.load`.

2. **Missing SNLI dataset locally.** The repository did not include the SNLI data files; `data/snli_1.0/` contained only an `analysis/` subfolder. Solution: downloaded the standard SNLI 1.0 distribution from Stanford NLP and unzipped it into `data/snli_1.0/`.

3. **Mapping free-form LLM output to a fixed label set.** Mistral was prompted to return one of {entailment, neutral, contradiction}, but LLM output is fundamentally free-form: it could capitalize, punctuate, or add commentary. Solution: a strict prompt with the instruction "Respond with EXACTLY ONE WORD" and `temperature=0` for determinism, plus a `parse_response` function that lowercases the output and finds whichever label keyword appears earliest. On 1,000 examples the parsing-failure rate was 0.0% the prompt and parser handled every response.

4. **Comparing models evaluated on different sample sizes.** Running Mistral on the full 9,842-example dev set would have taken approximately 25 minutes locally, while Bowman runs in about 1 minute. Solution: evaluated Mistral on a fixed 1,000-example random sample (seed=42). At n=1,000, the 95% margin of error on accuracy is approximately +/- 3%, which is small relative to the 17-point gap between the two models.

5. **Cross-codebase artifact management.** The Bowman evaluation lives inside the `compexp/nli` research repository, while Task 7 deliverables belong in the personal `LLM-Tasks` repository. Solution: kept evaluation scripts inside `compexp/nli` (where their dependencies live), and copied final result artifacts (script, accuracy files, predictions CSV) into `LLM-Tasks` with `task7_` prefixes.

## Files in this task

| File | Description |
|---|---|
| `task7_mistral_eval.py` | Script that evaluates Mistral on SNLI dev via Ollama |
| `task7_bowman_accuracy.txt` | Raw output of the Bowman evaluation |
| `task7_mistral_accuracy.txt` | Raw output of the Mistral evaluation |
| `task7_mistral_analysis.txt` | Confusion matrix and per-class accuracy |
| `task7_mistral_predictions.csv` | Per-example predictions: gt, pred, correct, raw response |
| `task7_README.md` | This report |

## Reproducibility

Bowman evaluation (run from `compexp/nli/`):

    python code/snli_eval.py --eval

Mistral evaluation (run from `compexp/nli/` with Ollama serving `mistral` on port 11434):

    python mistral_eval.py
