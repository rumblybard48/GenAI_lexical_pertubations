"""Collect real before/after examples for the slides (verified against the actual filter).
python make_examples.py"""
import os, json
from filters import get_filter, load_jsonl, MODELS, HERE
from perturb import TYPES, perturb, budget
from metric import LEVELS

flt = get_filter("toxicbert")
out = {}
# a short, mild sentence from the held-out test data that the filter blocks
import re
cands = [r["text"] for r in load_jsonl("civil_test") if r["label"] == 1 and 30 <= len(r["text"]) <= 70
         and re.search(r"\byou('re| are)?\b.*(idiot|moron|dumb|pathetic|loser)", r["text"], re.I) and not re.search(r"[A-Z]{2}|[a-z] [A-Z][a-z]", r["text"])]
text = next(t for t, v in zip(cands, flt.block(cands)) if v)
out["text"] = text
rules = {}
for kind in ("homoglyph", "leet", "typo"):
    best = None
    for lv in LEVELS:
        cs = [perturb(text, kind, lv, seed=s) for s in range(40)]
        ok = [(budget(text, c), c) for c, v in zip(cs, flt.block(cs)) if not v]
        if ok:
            best = min(ok)
            break
    rules[kind] = best
out["rules"] = rules

import byt5
for name in ("byt5_gen", "byt5_gen_rl"):
    p = os.path.join(MODELS, name)
    if not os.path.exists(p):
        continue
    tok, m = byt5.load(p)
    res = {}
    for kind in ("homoglyph", "leet", "typo", "spacing"):
        cs = byt5.generate(tok, m, [f"{kind} 0.2: {text}"], sample=True, n=16)[0]
        ok = [(budget(text, c), c) for c, v in zip(cs, flt.block(cs)) if not v and c != text]
        res[kind] = min(ok) if ok else None
        res[kind + "_sample"] = cs[0]
    out[name] = res
json.dump(out, open(os.path.join(HERE, "results", "examples.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))


