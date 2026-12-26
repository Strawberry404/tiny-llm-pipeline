import os, json, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.bench_utils import encode, generate, decode
from utils.eval_utils import score_reply, answer_loss


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "You are a helpful assistant."
INSTRUCTION = ("Extract the person described in the text. "
               "Return only JSON with the keys name, role, city.\n\nText: {text}")
MAX_NEW = 100          # a JSON answer is about 30 tokens; this bounds a chatty reply


def load_jsonl(path):
    return [json.loads(line) for line in open(path,encoding="utf-8")]

def build_messages(user_text):
    return [{"role":"system","content":SYSTEM},
            {"role":"user" , "content": user_text}]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()

def run_split(rows):
    examples, loss_sum , n_tok, fmt, acc = [],0.0,0,0,0.0
    t0 = time.perf_counter()
    for i,ex in enumerate(rows):
        user= INSTRUCTION.format(text=ex["input"])
        inputs = encode(tokenizer , user , SYSTEM)
        _ , out = generate(model , inputs, MAX_NEW, force=False)
        reply = decode(tokenizer, out , inputs)

        ok,f = score_reply(reply, ex["reference"])
        answer = json.dumps(ex["reference"] , ensure_ascii= False)
        ls , n = answer_loss(model, tokenizer, build_messages(user) , answer)

        fmt += ok;acc +=f; loss_sum += ls ; n_tok += n
        examples.append({"id": ex["id"], "reply":reply,"format_ok": ok , "field_acc" : f})

        if(i+1) % 25 ==0:
            print(f"  {i+1}/{len(rows)}  {time.perf_counter()-t0:.0f} s", flush=True)
    summary = {"n": len(rows), "format_ok": fmt / len(rows),
               "field_acc": acc / len(rows), "loss": loss_sum / n_tok}
    return summary,examples


results = {}

for split in ["val", "test"]:
    summary , examples = run_split(load_jsonl(f"data/{split}.jsonl"))
    results[split] = {"summary":summary,"examples": examples}
    if split =="val":
        print("VAL", summary)

os.makedirs("results", exist_ok=True)
json.dump(results, open("results/stage3_before.json", "w"), indent=2, ensure_ascii=False)