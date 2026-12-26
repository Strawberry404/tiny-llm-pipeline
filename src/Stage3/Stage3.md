# Stage 3: QLoRA fine-tune for JSON extraction

## Why
A base model answers "extract the person" in the right spirit but in the wrong shape (it wraps the JSON in a
code fence), which breaks any program that parses the reply. Fine-tuning is the cheap way to fix the format.
QLoRA (4-bit base + small LoRA adapter) is what fits training of a 1.5B model into 6 GB of VRAM.

## The task and the data
Input: a short paragraph about one person, with distractors (a colleague, another city, a company year).
Output: `{"name": ..., "role": ..., "city": ...}` and nothing else.
`scripts/make_dataset.py` builds 1000 train / 150 val / 150 test examples from templates (seed 42). Names are in
disjoint pools per split, and the script asserts that no text and no person appears in two splits.
`tests/test_dataset.py` checks the same things in CI.

## How
- `stage3_before.py`: baseline on val and test with the FP16 base (format_ok, field_acc, answer-only loss).
- `stage3_data.py`: chat template, labels = -100 on the prompt, `<|im_end|>` appended so the model learns to stop,
  padding masked. Its `__main__` decodes the graded tokens as a masking check.
- `stage3_train.py`: 4-bit NF4 base (bf16 compute), LoRA r=16, alpha 32, dropout 0.05 on all 7 linear modules,
  batch 2 x accumulation 8, lr 2e-4 cosine, 2 epochs, paged AdamW 8-bit, gradient checkpointing.
- `stage3_eval.py`: the same metrics on the adapted model. `stage3_plots.py`: before/after and loss plots.

Metrics (`src/utils/eval_utils.py`): `format_ok` = the whole reply is exactly one JSON object with exactly the
three keys. `field_acc` = fraction of the 3 values that are right, parsed leniently. `loss` = cross-entropy on
the answer tokens only.

## Results
| Quantity | Measured |
|---|---|
| 4-bit weights | 1.214 GB |
| Trainable LoRA parameters | 18,464,768 (2.04%), matches the hand calculation 16 x (3072+1792+1792+3072+10496+10496+10496) x 28 |
| Peak VRAM while training | 2.81 GB (fits 6 GB with room) |
| Training time | 126 steps in 1,517 s = 12.0 s/step, about 25 min |
| Train loss | 0.0546 (step 10) -> about 3e-5 after step 40 |

| | base FP16 | 4-bit + adapter |
|---|---|---|
| format_ok val / test | 0.000 / 0.007 | **1.000 / 1.000** |
| field_acc val / test | 0.849 / 0.842 | **1.000 / 1.000** |
| loss val / test | 0.2885 / 0.2867 | 4.6e-5 / 4.3e-5 |

The base model wrapped 150 of 150 val replies in a ```json fence. It knew the facts (field_acc 0.85); it lacked
format discipline. The fine-tune fixes exactly that.

## Caveats
- The data is templated and the test set uses the same templates, so 1.000 shows the task is easy and the pipeline
  works, not that the model generalizes to free-form text. A harder test set with unseen phrasings is still to do.
- Loss saturated by about step 40; 2 epochs is more than needed.
- The adapter was trained against the 4-bit base. Merging it into the FP16 base (Stage 4) is not the same model.
