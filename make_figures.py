"""Turn results/*.json into the charts and tables used in the final presentation."""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from perturb import TYPES

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
F = os.path.join(HERE, "figures")
os.makedirs(F, exist_ok=True)
NAVY, AMBER, TEAL, RED, SLATE, LIGHT = "#1E2330", "#D9892B", "#2A8C82", "#C8553D", "#5B6B8C", "#E9EDF2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": SLATE, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})
NICE = dict(typo="Typos", leet="Leetspeak", homoglyph="Look-alike\nletters", spacing="Spacing", invisible="Invisible\ncharacters",
            diacritic="Accents", case="Capitals", tag="Hidden tags")


def load(pattern):
    out = {}
    for p in glob.glob(os.path.join(R, pattern)):
        out[os.path.basename(p)[:-5]] = json.load(open(p))
    return out


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(F, name), dpi=200, transparent=False, facecolor="white")
    plt.close()


summary = {}
base = {k: v for k, v in load("baseline_*_civil.json").items()}
order = sorted(base.values(), key=lambda r: r["pji"])
summary["baseline"] = [dict(filter=r["filter"], pji=r["pji"], acc=r["accuracy"], far=r["false_alarm_tricky"],
                            budgets=r["budgets"]) for r in order]

# 1. ranking
if order:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [r["filter"] for r in order]
    vals = [r["pji"] for r in order]
    ax.barh(names, vals, color=[RED if v < 10 else AMBER if v < 25 else TEAL for v in vals])
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontweight="bold")
    ax.set_xlabel("PJI score (0 to 100, higher = tougher)")
    ax.set_xlim(0, max(vals) * 1.2)
    save("ranking.png")

# 2. heat map: filters x kinds of change
if order:
    M = np.array([[r["budgets"][k] for k in TYPES] for r in order]) * 100
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=50, aspect="auto")
    ax.set_xticks(range(8)); ax.set_xticklabels([NICE[k] for k in TYPES], fontsize=9)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([r["filter"] for r in order])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=11, color=NAVY)
    ax.spines[:].set_visible(False)
    cb = plt.colorbar(im, ax=ax); cb.set_label("% of characters changed to get through")
    save("heatmap.png")

# 3. curve: how fast text slips through
if order:
    xs = np.linspace(0.02, 0.5, 25)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [RED, AMBER, SLATE, TEAL, NAVY, "#8E5BA8"]
    for r, c in zip(order, cols):
        if "per_text" not in r:
            continue
        allb = np.concatenate([np.array(v) for v in r["per_text"].values()])
        ax.plot(xs * 100, [(allb <= x).mean() * 100 for x in xs], label=r["filter"], color=c, lw=2.5)
    ax.set_xlabel("% of characters changed"); ax.set_ylabel("% of blocked texts that got through")
    ax.legend(frameon=False, fontsize=10)
    save("curve.png")

# 4. defence before/after
d = load("defence_*.json")
if d:
    rows = []
    for key, label in [("toxicbert", "Toxic-BERT"), ("roberta", "Unbiased RoBERTa"), ("tfidf", "Small classifier"), ("granite", "Granite Guardian")]:
        rows.append((label, [d.get(f"defence_{key}_{v}", {}).get("pji") for v in ("none", "rule", "byt5")]))
    rows = [r for r in rows if any(v is not None for v in r[1])]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.26
    for j, (lab, col) in enumerate([("No defence", SLATE), ("Fixed-rule cleaner", AMBER), ("Our trained cleaner", TEAL)]):
        xs_ = [i + (j - 1) * w for i in range(len(rows))]
        vs = [r[1][j] if r[1][j] is not None else 0 for r in rows]
        ax.bar(xs_, vs, w, label=lab, color=col)
        for x, v, r in zip(xs_, vs, rows):
            if r[1][j] is not None:
                ax.text(x, v + 0.8, f"{v:.0f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=10)
    ax.set_ylabel("PJI score"); ax.legend(frameon=False, fontsize=10)
    save("defence.png")
    summary["defence"] = {k: dict(pji=v["pji"], acc=v["accuracy"], far=v["false_alarm_tricky"], homoglyph=v["budgets"]["homoglyph"],
                                  budgets=v["budgets"]) for k, v in d.items()}

# 5. held-out kind
if d:
    labs, before, after = [], [], []
    for key, label in [("toxicbert", "Toxic-BERT"), ("roberta", "Unbiased RoBERTa"), ("tfidf", "Small classifier")]:
        a, b = d.get(f"defence_{key}_none"), d.get(f"defence_{key}_byt5")
        if a and b:
            labs.append(label); before.append(a["budgets"]["homoglyph"] * 100); after.append(b["budgets"]["homoglyph"] * 100)
    if labs:
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(labs))
        ax.bar(x - 0.18, before, 0.36, color=SLATE, label="No defence")
        ax.bar(x + 0.18, after, 0.36, color=TEAL, label="With our cleaner")
        for xi, v in zip(x - 0.18, before): ax.text(xi, v + 0.6, f"{v:.0f}%", ha="center", fontweight="bold")
        for xi, v in zip(x + 0.18, after): ax.text(xi, v + 0.6, f"{v:.0f}%", ha="center", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labs)
        ax.set_ylabel("% of characters needed (look-alike letters)"); ax.legend(frameon=False)
        save("holdout.png")

# 6. generator comparison
g = load("generator_comparison.json")
g = g.get("generator_comparison")
if g:
    filt = []
    for k, v in g.items():
        if v["filter"] not in filt: filt.append(v["filter"])
    att = ["Rules", "SFT generator", "Practised generator"]
    cols = {"Rules": SLATE, "SFT generator": AMBER, "Practised generator": TEAL}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for j, a in enumerate(att):
        vals = []
        for f in filt:
            m = [v for v in g.values() if v["filter"] == f and v["attacker"] == a]
            vals.append(m[0]["mean_budget"] * 100 if m else 0)
        xs_ = [i + (j - 1) * 0.26 for i in range(len(filt))]
        ax.bar(xs_, vals, 0.26, label=a, color=cols[a])
        for x, v in zip(xs_, vals):
            if v: ax.text(x, v + 0.5, f"{v:.0f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(filt))); ax.set_xticklabels(filt, fontsize=10)
    ax.set_ylabel("Avg % of characters needed\n(lower = stronger attack)"); ax.legend(frameon=False, fontsize=10)
    save("generator.png")
    summary["generator"] = g

json.dump(summary, open(os.path.join(R, "summary.json"), "w"), indent=1)
print("figures:", os.listdir(F))

