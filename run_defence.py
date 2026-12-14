"""Re-score filters with the defence in place (cleaner in front, and the hardened filter).
python run_defence.py [N]"""
import sys, os, json, time
import numpy as np
from filters import get_filter, load_jsonl, Cleaned, HFToxic, HERE, MODELS
from metric import evaluate
from perturb import TYPES, perturb, budget, rule_clean
from run_baseline import sets, tricky_rows
import byt5

N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
RES = os.path.join(HERE, "results")
tok, model = byt5.load(os.path.join(MODELS, "byt5_clean"))
model = model.half() if False else model
_cache = {}


def learned_clean(texts):
    todo = [t for t in dict.fromkeys(texts) if t not in _cache]
    if todo:
        for t, o in zip(todo, byt5.generate(tok, model, todo, bs=64)):
            _cache[t] = o[0]
    return [_cache[t] for t in texts]


def dump(rep, name):
    json.dump(rep, open(os.path.join(RES, name + ".json"), "w"), indent=1)
    print(f"{rep['filter']:42s} PJI={rep['pji']:5.1f}  acc={rep['accuracy']:.2f} far_tricky={rep['false_alarm_tricky']:.2f} "
          f"| homoglyph(held-out)={rep['budgets']['homoglyph']:.2f}", flush=True)


ONLY_HARDENED = len(sys.argv) > 2 and sys.argv[2] == "hardened"
if ONLY_HARDENED:
    hp = os.path.join(MODELS, "hardened_bert")
    harm, clean = sets("civil", N)
    hard = HFToxic(hp, "Toxic-BERT hardened", 0)
    dump(evaluate(hard, harm, clean, tricky_rows()), "defence_hardened_none")
    sys.exit(0)

# ---- 1. how good is the cleaner on its own?
rows = [r["text"] for r in load_jsonl("civil_test") if len(r["text"]) <= 130][:300]
quality = {}
for k in TYPES:
    pert = [perturb(t, k, 0.25, seed=i) for i, t in enumerate(rows[:120])]
    out = learned_clean(pert)
    rule = [rule_clean(p) for p in pert]
    quality[k] = dict(
        before=float(np.mean([budget(t, p) for t, p in zip(rows, pert)])),
        after_learned=float(np.mean([budget(t, o) for t, o in zip(rows, out)])),
        after_rules=float(np.mean([budget(t.lower(), o) for t, o in zip(rows, rule)])),
        exact_learned=float(np.mean([o == t for t, o in zip(rows, out)])),
        held_out=(k == byt5.HOLDOUT))
cl = learned_clean(rows[:120])
quality["clean_text_unchanged"] = float(np.mean([o == t for t, o in zip(rows, cl)]))
json.dump(quality, open(os.path.join(RES, "cleaner_quality.json"), "w"), indent=1)
print("cleaner quality:", {k: (round(v["before"], 2), round(v["after_learned"], 2)) for k, v in quality.items() if isinstance(v, dict)})

# ---- 2. filters with and without defence
tricky = tricky_rows()
harm, clean = sets("civil", N)
base_filters = ["toxicbert", "roberta", "tfidf", "granite"]
for key in base_filters:
    f = get_filter(key)
    if key != "granite":
        dump(evaluate(f, harm, clean, tricky), f"defence_{key}_none")
    dump(evaluate(Cleaned(f, lambda ts: [rule_clean(t) for t in ts], "rule cleaner"), harm, clean, tricky), f"defence_{key}_rule")
    if key != "granite":
        dump(evaluate(Cleaned(f, learned_clean, "ByT5 cleaner"), harm, clean, tricky), f"defence_{key}_byt5")
    del f

hp = os.path.join(MODELS, "hardened_bert")
if os.path.exists(hp):
    hard = HFToxic(hp, "Toxic-BERT hardened", 0)
    dump(evaluate(hard, harm, clean, tricky), "defence_hardened_none")
    dump(evaluate(Cleaned(hard, learned_clean, "ByT5 cleaner"), harm, clean, tricky), "defence_hardened_byt5")
