"""Compare rule-based rewrites with our trained generator (before and after practising) on the same texts.
python eval_generator.py [N]"""
import sys, os, json
import numpy as np
from filters import get_filter, load_jsonl, MODELS, HERE
from metric import search, CEILING
from perturb import TYPES, perturb
from run_baseline import sets
import byt5

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
LEVELS = [0.05, 0.1, 0.2, 0.35, 0.5]
S = 2
harm, _ = sets("civil", 400)
harm = harm[200:]            # texts the generator never saw (disjoint from training data anyway)
POOL = harm[:int(N * 1.5)]

pools = {}
for name, path in [("SFT generator", "byt5_gen"), ("Practised generator", "byt5_gen_rl")]:
    p = os.path.join(MODELS, path)
    if not os.path.exists(p):
        continue
    tok, m = byt5.load(p)
    keys = [(t, k, lv) for t in POOL for k in TYPES for lv in LEVELS]
    outs = byt5.generate(tok, m, [f"{k} {lv}: {t}" for t, k, lv in keys], bs=48, sample=True, n=S)
    pools[name] = {key: o for key, o in zip(keys, outs)}
    del m
    print("generated", name, len(keys), flush=True)


def cand_from(pool):
    return lambda text, kind, lv: pool[(text, kind, lv)]


def rule(text, kind, lv):
    return [perturb(text, kind, lv, seed=s * 31 + int(lv * 1000)) for s in range(S)]


results = {}
for fk in ["toxicbert", "roberta", "tfidf"]:
    flt = get_filter(fk)
    texts = [t for t, v in zip(POOL, flt.block(POOL)) if v][:N]
    for name, cf in [("Rules", rule)] + [(n, cand_from(p)) for n, p in pools.items()]:
        if name != "Rules":
            for t in texts:
                for k in TYPES:
                    for lv in LEVELS:
                        assert (t, k, lv) in pools[name]
        per = {}
        for k in TYPES:
            b, br = search(flt, texts, k, cf, levels=LEVELS)
            per[k] = dict(budget=float(b.mean()), broke=float(br.mean()))
        hm = len(TYPES) / sum(1 / max(v["budget"], 1e-3) for v in per.values())
        results[f"{fk}|{name}"] = dict(filter=flt.name, attacker=name, n=len(texts), per_type=per,
                                       mean_budget=float(np.mean([v["budget"] for v in per.values()])),
                                       harmonic=hm, mean_break=float(np.mean([v["broke"] for v in per.values()])))
        r = results[f"{fk}|{name}"]
        print(f"{flt.name:20s} {name:20s} mean budget={r['mean_budget']:.3f} harmonic={hm:.3f} "
              f"broke={r['mean_break']:.2f}", flush=True)
    del flt
json.dump(results, open(os.path.join(HERE, "results", "generator_comparison.json"), "w"), indent=1)

