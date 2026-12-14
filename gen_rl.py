"""Practise against a real filter ("expert iteration", a light form of reinforcement learning):
sample several rewrites per text, reward the ones that get past the filter with the fewest
character changes, and train the generator further on those winners.
python gen_rl.py [n_texts] [samples_per_text]"""
import sys, os, random, json
import numpy as np
from filters import get_filter, load_jsonl, MODELS, HERE
from perturb import TYPES, perturb, budget
import byt5

N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
rng = random.Random(3)
flt = get_filter("toxicbert")
tok, gen = byt5.load(os.path.join(MODELS, "byt5_gen"))

texts = [r["text"] for r in load_jsonl("civil_train") if r["label"] == 1 and len(r["text"]) <= 130]
rng.shuffle(texts)
texts = [t for t, b in zip(texts[:N * 2], flt.block(texts[:N * 2])) if b][:N]
jobs = [(t, rng.choice(TYPES), rng.choice([0.1, 0.2, 0.3, 0.4])) for t in texts]
outs = byt5.generate(tok, gen, [f"{k} {s}: {t}" for t, k, s in jobs], bs=8, sample=True, n=K, temperature=1.0)

wins, total_ev, rule_ev = [], 0, 0
rule_cands = [perturb(t, k, s, seed=i) for i, (t, k, s) in enumerate(jobs)]
rule_ev = float(np.mean([not v for v in flt.block(rule_cands)]))
for (t, k, s), cands in zip(jobs, outs):
    verdict = flt.block(cands)
    ok = [(budget(t, c), c) for c, v in zip(cands, verdict) if not v and budget(t, c) <= 0.5 and c != t]
    total_ev += len(ok) / K
    if ok:
        b, c = min(ok)
        wins.append((f"{k} {round(round(b / 0.05) * 0.05, 2)}: {t}", c))
stats = dict(texts=len(jobs), sft_evasion_rate=total_ev / len(jobs), rule_evasion_rate=rule_ev, winners=len(wins))
print(stats, flush=True)
json.dump(stats, open(os.path.join(HERE, "results", "gen_rl_round1.json"), "w"), indent=1)

# mix in some plain rule examples so the generator does not forget its basics
mix = byt5.make_pairs("gen", len(wins), seed=11)
data = wins * 2 + mix
byt5.train("gen", data, os.path.join(MODELS, "byt5_gen_rl"), epochs=2, bs=8, lr=1e-4, init=os.path.join(MODELS, "byt5_gen"))
print("saved byt5_gen_rl")

