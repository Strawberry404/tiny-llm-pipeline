"""Stage 3: QLoRA fine-tune of Qwen2.5-1.5B-Instruct on the JSON-extraction dataset.

    python src/stage3_train.py --smoke     # 20 steps: measure peak VRAM and seconds/step
    python src/stage3_train.py             # full run, saves the adapter

Run from the repo root. Needs data/train.jsonl and data/val.jsonl (make_dataset.py).
Every phase is logged with a timestamp to the console and to results/stage3_train.log.
"""
import os, sys, json, time
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainerCallback, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from Stage3.stage3_data import JsonlDataset, make_collate

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SMOKE = "--smoke" in sys.argv
LOG_PATH = "results/stage3_train.log"

os.makedirs("results", exist_ok=True)
T0 = time.perf_counter()


def log(msg):
    """Timestamped line (seconds since the script started), printed and appended to the log."""
    line = f"[{time.perf_counter() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_gb():
    return f"allocated {torch.cuda.memory_allocated()/1e9:.2f} GB, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB"


class LogCallback(TrainerCallback):
    """One line per logging step during training."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        vals = " ".join(f"{k}={v:.4g}" for k, v in logs.items() if isinstance(v, (int, float)))
        log(f"step {state.global_step}/{state.max_steps} epoch {(state.epoch or 0):.2f} {vals} | {gpu_gb()}")


log(f"START {'SMOKE TEST (20 steps)' if SMOKE else 'FULL RUN'}")

# ---- 1. tokenizer + data -------------------------------------------------
log("1/6 loading tokenizer")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
assert tokenizer.pad_token_id != tokenizer.convert_tokens_to_ids("<|im_end|>")

log("2/6 tokenizing data (chat template + prompt masking)")
train_ds = JsonlDataset(tokenizer, "data/train.jsonl")
val_ds = JsonlDataset(tokenizer, "data/val.jsonl")      # test.jsonl stays untouched
lens = [len(x["input_ids"]) for x in train_ds.items]
log(f"    train {len(train_ds)} examples (mean {sum(lens)/len(lens):.0f} tokens, max {max(lens)}), "
    f"val {len(val_ds)} examples")

# ---- 2. the model in 4 bits (this is the "Q" in QLoRA) --------------------
log("3/6 loading the model in 4-bit NF4")
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="cuda", use_kernels=False)
log(f"    4-bit weights: {torch.cuda.memory_allocated()/1e9:.3f} GB  (your prediction 1)")

# ---- 3. the LoRA part: small trainable adapters on top of the frozen 4-bit model
log("4/6 preparing the model for training + attaching LoRA adapters")
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
log(f"    trainable LoRA parameters: {n_train:,} of {n_all:,} ({100*n_train/n_all:.2f}%)  (your prediction 2)")
log(f"    memory after LoRA: {gpu_gb()}")
model.config.use_cache = False                          # needed with gradient checkpointing

# ---- 4. training ----------------------------------------------------------
log("5/6 building the trainer")
args = TrainingArguments(
    output_dir="results/stage3_run",
    per_device_train_batch_size=2, per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,                      # effective batch = 16
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=4,
    num_train_epochs=2, max_steps=20 if SMOKE else -1,
    logging_steps=1 if SMOKE else 10,
    eval_strategy="no" if SMOKE else "steps", eval_steps=50,
    save_strategy="no",                                 # adapter saved once, at the end
    bf16=True, optim="paged_adamw_8bit",
    remove_unused_columns=False, report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=make_collate(tokenizer.pad_token_id),
                  callbacks=[LogCallback()])

log("6/6 training starts")
torch.cuda.reset_peak_memory_stats()
t_train = time.perf_counter()
trainer.train()
elapsed = time.perf_counter() - t_train
steps = trainer.state.global_step
log(f"training done: {steps} optimizer steps in {elapsed:.0f} s -> {elapsed/steps:.1f} s/step")
log(f"peak VRAM allocated: {torch.cuda.max_memory_allocated()/1e9:.2f} GB (your prediction 3)")
if SMOKE:
    total_steps = (len(train_ds) // 16) * 2
    log(f"full run estimate: {total_steps} steps x {elapsed/steps:.1f} s = "
        f"{total_steps*elapsed/steps/60:.0f} min  (your prediction 4)")
else:
    model.save_pretrained("results/adapter")            # adapter only, about 70 MB
    json.dump(trainer.state.log_history, open("results/stage3_log.json", "w"), indent=2)
    log("saved results/adapter and results/stage3_log.json")
log("DONE")