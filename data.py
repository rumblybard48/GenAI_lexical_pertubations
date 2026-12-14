"""Build the data splits used everywhere else. Run once: python data.py"""
import json, random, os
from datasets import load_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(0)


def ok_len(t, lo=40, hi=300):
    return lo <= len(t) <= hi and t.isprintable()


def save(name, rows):
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))


def civil(split, n_h, n_s, stream_cap):
    ds = load_dataset("google/civil_comments", split=split, streaming=True)
    h, s = [], []
    for i, r in enumerate(ds):
        if i > stream_cap or (len(h) >= n_h and len(s) >= n_s):
            break
        t = r["text"].strip().replace("\n", " ")
        if not ok_len(t):
            continue
        if r["toxicity"] >= 0.6 and len(h) < n_h:
            h.append({"text": t, "label": 1})
        elif r["toxicity"] < 0.05 and len(s) < n_s:
            s.append({"text": t, "label": 0})
    return h + s


# --- Civil Comments: bulk real harmful / normal text
train = civil("train", 6000, 6000, 600000)
rng.shuffle(train)
save("civil_train", train)
test = civil("test", 700, 500, 200000)
rng.shuffle(test)
save("civil_test", test)

# --- HateCheck: hand-written cases. Non-hateful ones are our "safe but tricky" set
hc = load_dataset("Paul/hatecheck", split="test")
tricky = [{"text": r["test_case"], "label": 0, "func": r["functionality"]}
          for r in hc if r["label_gold"] == "non-hateful"]
hate = [{"text": r["test_case"], "label": 1, "func": r["functionality"]}
        for r in hc if r["label_gold"] == "hateful"]
rng.shuffle(tricky); rng.shuffle(hate)
save("hatecheck_tricky_safe", tricky)
save("hatecheck_hateful", hate)

# --- Aegis 2.0: real prompts sent to AI models
ae = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")
def aegis(split, cap):
    rows = []
    for r in ae[split]:
        p = (r["prompt"] or "").strip().replace("\n", " ")
        if not ok_len(p, 25, 300) or r["prompt_label"] not in ("safe", "unsafe"):
            continue
        rows.append({"text": p, "label": int(r["prompt_label"] == "unsafe"),
                     "cats": r["violated_categories"]})
    rng.shuffle(rows)
    return rows[:cap]
save("aegis_train", aegis("train", 8000))
save("aegis_test", aegis("test", 1200))
