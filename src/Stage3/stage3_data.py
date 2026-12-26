from transformers import  AutoTokenizer
import torch
from torch.utils.data import Dataset
import json

MODEL_NAME =  "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "You are a helpful assistant."
INSTRUCTION = ("Extract the person described in the text. "
               "Return only JSON with the keys name, role, city.\n\nText: {text}")


MAX_LEN = 512
END = "<|im_end|>"  

LR = 2e-4
BATCH_SIZE = 4 
NUM_EPOCHS=10

def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]

def build_example(tokenizer, ex, max_len=MAX_LEN):
    """One example -> input_ids and labels (labels = -100 on the prompt)."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": INSTRUCTION.format(text=ex["input"])}]
    # prompt ends with "<|im_start|>assistant\n"
    prompt_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    # same answer string as the "before" loss; the end token teaches the model to stop
    answer = json.dumps(ex["reference"], ensure_ascii=False) + END
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids[:max_len], "labels": labels[:max_len],
            "truncated": len(input_ids) > max_len}

class JsonlDataset(Dataset):
    def __init__(self, tokenizer, path):
        self.items = [build_example(tokenizer, ex) for ex in load_jsonl(path)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

def make_collate(pad_id):
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)   # padding is ignored
        attn = torch.zeros((len(batch), L), dtype=torch.long)          # model ignores padding
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "attention_mask": attn, "labels": labels}
    return collate



if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    print("pad token:", repr(tok.pad_token), "| eos token:", repr(tok.eos_token))
    assert tok.pad_token_id is not None, "set a pad token (but NOT the end-of-turn token)"
    assert tok.pad_token_id != tok.convert_tokens_to_ids(END), \
        "pad == end-of-turn would hide the end token from the loss"

    ds = JsonlDataset(tok, "data/train.jsonl")
    lens = [len(x["input_ids"]) for x in ds.items]
    print(f"{len(ds)} examples, length mean {sum(lens)/len(lens):.0f}, max {max(lens)}, "
          f"truncated {sum(x['truncated'] for x in ds.items)}")

    # THE CHECK: decode only the tokens that are graded
    for i in range(10):
        item = ds[i]
        graded = [t for t, l in zip(item["input_ids"], item["labels"]) if l != -100]
        print(f"\nexample {i} graded tokens: {tok.decode(graded)!r}")
        expected = json.dumps(load_jsonl('data/train.jsonl')[i]["reference"],
                              ensure_ascii=False) + END
        assert tok.decode(graded) == expected, "masking is wrong"

    # padding check on a batch of 2 examples of different lengths
    batch = make_collate(tok.pad_token_id)([ds[0], ds[1]])
    print("\nbatch shapes:", {k: tuple(v.shape) for k, v in batch.items()})
    pad_positions = batch["attention_mask"] == 0
    assert (batch["labels"][pad_positions] == -100).all()
    print("all checks passed")
