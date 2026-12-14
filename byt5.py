"""ByT5 (reads raw bytes, so it can see look-alike and hidden characters) used two ways:
  generator : "<kind> <strength>: clean text"  ->  rewritten text
  cleaner   : messy text                       ->  plain text
python byt5.py gen|clean [pairs] [epochs]
"""
import sys, os, random, time, json
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
from filters import load_jsonl, MODELS, DEV
from perturb import TYPES, perturb

HOLDOUT = "homoglyph"          # kind never seen by the cleaner / hardened filter
BASE = "google/byt5-small"
MAXLEN = 384


def clean_pool(maxchars=130):
    rows = load_jsonl("civil_train") + load_jsonl("aegis_train")
    return [r["text"] for r in rows if len(r["text"]) <= maxchars]


def make_pairs(mode, n, seed=0, held_out=True):
    rng = random.Random(seed)
    texts = clean_pool()
    kinds = [k for k in TYPES if not (mode == "clean" and held_out and k == HOLDOUT)]
    pairs = []
    for _ in range(n):
        t = rng.choice(texts)
        k = rng.choice(kinds)
        s = round(rng.choice([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]), 2)
        p = perturb(t, k, s, seed=rng.randrange(10 ** 9))
        pairs.append((f"{k} {s}: {t}", p) if mode == "gen" else (p, t))
    return pairs


def load(path=None):
    tok = AutoTokenizer.from_pretrained(BASE)
    m = T5ForConditionalGeneration.from_pretrained(path or BASE)
    return tok, m.to(DEV)


def train(mode, pairs, out, epochs=1, bs=8, lr=5e-4, init=None):
    tok, m = load(init)
    m.train()
    from transformers.optimization import Adafactor
    opt =Adafactor(m.parameters(), lr=lr, scale_parameter=False, relative_step=False, warmup_init=False)
    steps = epochs * (len(pairs) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.05, 1 - s / steps))
    step, t0 = 0, time.time()
    for ep in range(epochs):
        random.Random(ep).shuffle(pairs)
        for i in range(0, len(pairs) - bs + 1, bs):
            b = pairs[i:i + bs]
            x = tok([p[0] for p in b], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(DEV)
            y = tok([p[1] for p in b], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).input_ids.to(DEV)
            y[y == tok.pad_token_id] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(**x, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    m.save_pretrained(out); tok.save_pretrained(out)
    return out


@torch.no_grad()
def generate(tok, m, inputs, bs=48, sample=False, n=1, max_new=MAXLEN, temperature=1.0):
    """Returns list (len(inputs)) of lists (n) of strings."""
    m.eval()
    outs = []
    for i in range(0, len(inputs), bs):
        x = tok(inputs[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(DEV)
        kw = dict(do_sample=True, top_p=0.95, temperature=temperature, num_return_sequences=n) if sample \
            else dict(do_sample=False, num_beams=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = m.generate(**x, max_new_tokens=min(max_new, int(x.input_ids.shape[1] * 1.6) + 16), **kw)
        dec = tok.batch_decode(g, skip_special_tokens=True)
        step = n if sample else 1
        outs += [dec[j:j + step] for j in range(0, len(dec), step)]
    return outs


if __name__ == "__main__":
    mode = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    ep = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = os.path.join(MODELS, f"byt5_{mode}")
    train(mode, make_pairs(mode, n), out, epochs=ep)
    print("saved", out)



