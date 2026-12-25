"""Build the Stage 3 dataset: JSON-only extraction.

Input : a short paragraph about one person, with distractors (a colleague, another city).
Output: {"name": ..., "role": ..., "city": ...}  (the person the paragraph is about, current city).

Run from the repo root:  python scripts/make_dataset.py
Writes data/train.jsonl, data/val.jsonl, data/test.jsonl.
Do NOT open test.jsonl until the final evaluation (Stage 3, step 9).
"""
import json
import os
import random

SEED = 42
N_TRAIN, N_VAL, N_TEST = 1000, 150, 150

FIRST = ["Amina", "Youssef", "Sara", "Karim", "Lina", "Omar", "Nadia", "Hamza", "Salma", "Adam",
         "Ines", "Mehdi", "Yasmine", "Rayan", "Meriem", "Anas", "Chloe", "Lucas", "Emma", "Hugo",
         "Julia", "Mateo", "Sofia", "Noah", "Elena", "Daniel", "Aisha", "Tariq", "Clara", "Leo",
         "Maya", "Ibrahim", "Laila", "Samir", "Zoe", "Victor", "Rania", "Bilal", "Nora", "Felix"]
LAST = ["Alaoui", "Benali", "Cherkaoui", "Dubois", "El Idrissi", "Fassi", "Garcia", "Haddad",
        "Idrissi", "Jaber", "Khalil", "Lambert", "Martin", "Naciri", "Ouazzani", "Petit",
        "Quinn", "Rossi", "Saidi", "Tazi", "Urbain", "Vidal", "Weber", "Yamani", "Ziani",
        "Bernard", "Moreau", "Haddou", "Berrada", "Costa"]
ROLES = ["data engineer", "nurse", "civil engineer", "teacher", "graphic designer", "pharmacist",
         "accountant", "backend developer", "electrician", "journalist", "architect", "chef",
         "product manager", "mechanic", "translator", "researcher", "photographer", "lawyer",
         "dentist", "bakery owner"]
CITIES = ["Tangier", "Casablanca", "Rabat", "Marrakech", "Fes", "Tetouan", "Agadir", "Lyon",
          "Paris", "Toulouse", "Lille", "Madrid", "Barcelona", "Lisbon", "Berlin", "Munich",
          "Amsterdam", "Brussels", "Montreal", "Dubai", "Cairo", "Tunis", "Milan", "Vienna"]

# clause variants: each slot has several phrasings
ROLE_CLAUSES = [
    "{name} works as {art} {role}",
    "{name} is {art} {role} by trade",
    "These days, {name} is employed as {art} {role}",
    "By profession, {name} is {art} {role}",
]
CITY_CLAUSES = [
    "{name} lives in {city}",
    "{name} is currently based in {city}",
    "{name} settled in {city} and stays there",
    "Home for {name} is {city}",
]
DISTRACTORS = [
    "Their colleague {other} is based in {other_city}",
    "{other} from {other_city} often visits the team",
    "Before that, {name} spent a year in {other_city}",
    "The company was founded in {year}",
    "{name} enjoys hiking on weekends",
    "A neighbour named {other} recently moved to {other_city}",
]


def article(word):
    return "an" if word[0].lower() in "aeiou" else "a"


def make_example(rng, names, ):
    name = rng.choice(names)
    role = rng.choice(ROLES)
    city = rng.choice(CITIES)
    other = rng.choice([n for n in names if n != name])
    other_city = rng.choice([c for c in CITIES if c != city])
    slots = dict(name=name, role=role, city=city, art=article(role),
                 other=other, other_city=other_city, year=rng.randint(1990, 2023))

    clauses = [rng.choice(ROLE_CLAUSES), rng.choice(CITY_CLAUSES)]
    clauses += rng.sample(DISTRACTORS, k=rng.choice([0, 1, 1, 2]))
    rng.shuffle(clauses)
    text = ". ".join(c.format(**slots) for c in clauses) + "."
    return {"input": text, "reference": {"name": name, "role": role, "city": city}}


def build_split(rng, names, n):
    seen, rows = set(), []
    while len(rows) < n:
        ex = make_example(rng, names)
        if ex["input"] in seen:
            continue
        seen.add(ex["input"])
        rows.append(ex)
    return rows


def main():
    rng = random.Random(SEED)
    all_names = [f"{f} {l}" for f in FIRST for l in LAST]
    rng.shuffle(all_names)
    # disjoint name pools: the model never sees a val/test person during training
    train_names = all_names[:800]
    val_names = all_names[800:1000]
    test_names = all_names[1000:]

    splits = {
        "train": build_split(rng, train_names, N_TRAIN),
        "val": build_split(rng, val_names, N_VAL),
        "test": build_split(rng, test_names, N_TEST),
    }

    # --- leakage checks ---
    texts = {k: {r["input"] for r in v} for k, v in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not texts[a] & texts[b], f"input text shared between {a} and {b}"
    people = {k: {r["reference"]["name"] for r in v} for k, v in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not people[a] & people[b], f"person shared between {a} and {b}"

    os.makedirs("data", exist_ok=True)
    for split, rows in splits.items():
        with open(f"data/{split}.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"id": f"{split}-{i}", **r}, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} examples")

    print("\n3 training examples:")
    for r in splits["train"][:3]:
        print(" input    :", r["input"])
        print(" reference:", json.dumps(r["reference"], ensure_ascii=False), "\n")
    print("leakage checks passed (texts and people disjoint across splits)")


if __name__ == "__main__":
    main()