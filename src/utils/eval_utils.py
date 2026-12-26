# src/eval_utils.py
import json, re

def lenient_parse(text):
    """Find a JSON object even inside a code fence or extra chatter."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None

def score_reply(text, reference):
    # strict: the WHOLE reply must be one JSON object, with exactly the right keys
    try:
        strict = json.loads(text.strip())
    except json.JSONDecodeError:
        strict = None
    format_ok = isinstance(strict, dict) and set(strict) == set(reference)
    # content: did it get the facts right, even if the format was messy?
    obj = lenient_parse(text) or {}
    field_acc = sum(obj.get(k) == v for k, v in reference.items()) / len(reference)
    return format_ok, field_acc

def answer_loss(model, tokenizer, messages, answer_text):
    """Cross-entropy on the answer tokens only. Returns (sum_of_loss, n_tokens)."""
    import torch  # imported here so score_reply / lenient_parse work without torch (CI, API image)
    with torch.no_grad():
        return _answer_loss(model, tokenizer, messages, answer_text)


def _answer_loss(model, tokenizer, messages, answer_text):
    prompt_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": answer_text}],
        return_tensors="pt", return_dict=True).to("cuda")
    labels = full["input_ids"].clone()
    labels[:, : prompt_ids["input_ids"].shape[1]] = -100      # ignore the prompt
    loss = model(**full, labels=labels).loss                   # mean over answer tokens
    n = (labels[:, 1:] != -100).sum().item()
    return loss.item() * n, n