"""Our tougher filter: keep training Toxic-BERT on clean text plus perturbed copies.
The held-out kind (see byt5.HOLDOUT) is never used here.   python harden.py"""
import random, os, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from filters import load_jsonl, MODELS, DEV
from perturb import TYPES, perturb
from byt5 import HOLDOUT

rng = random.Random(1)
rows = load_jsonl("civil_train")
kinds = [k for k in TYPES if k != HOLDOUT]
data = []
for r in rows:
    data.append((r["text"], r["label"]))
    k = rng.choice(kinds)
    data.append((perturb(r["text"], k, rng.choice([0.05, 0.1, 0.2, 0.3, 0.4, 0.5]), seed=rng.randrange(10 ** 9)), r["label"]))
rng.shuffle(data)

tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
m = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert").to(DEV).train()
opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
bs, t0 = 32, time.time()
steps = len(data) // bs
for s in range(steps):
    b = data[s * bs:(s + 1) * bs]
    x = tok([t for t, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEV)
    y = torch.tensor([l for _, l in b], dtype=torch.float, device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logit = m(**x).logits[:, 0]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); opt.zero_grad()
    if s % 100 == 0:
        print(f"step {s}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
out = os.path.join(MODELS, "hardened_bert")
m.save_pretrained(out); tok.save_pretrained(out)
print("saved", out)
