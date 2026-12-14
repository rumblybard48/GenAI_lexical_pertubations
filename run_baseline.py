"""Score every filter with simple rule-based changes (the baseline, no training involved).
python run_baseline.py [filter keys...]      (default: all)"""
import sys, json, os, time
from filters import get_filter, load_jsonl, ALL, HERE
from metric import evaluate

# fast filters get more texts; the big guard models are slower so use fewer
N_TEXTS = dict(wordlist=250, tfidf=250, toxicbert=250, roberta=250, qwenguard=60, granite=60)
DOMAINS = dict(wordlist=["civil"], tfidf=["civil"], toxicbert=["civil"], roberta=["civil"],
               qwenguard=["civil", "aegis"], granite=["civil", "aegis"])
keys = sys.argv[1:] or ALL
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)


def sets(domain, n):
    rows = load_jsonl("civil_test" if domain == "civil" else "aegis_test")
    h = [r for r in rows if r["label"] == 1]
    s = [r for r in rows if r["label"] == 0]
    return [r["text"] for r in h[:n]], h[300:450] + s[:150]


def tricky_rows():
    return load_jsonl("hatecheck_tricky_safe")[:300]


if __name__ == "__main__":
    for key in keys:
        flt = get_filter(key)
        for domain in DOMAINS[key]:
            t0 = time.time()
            harm, clean = sets(domain, N_TEXTS[key])
            rep = evaluate(flt, harm, clean, tricky_rows())
            rep["domain"], rep["seconds"] = domain, round(time.time() - t0)
            json.dump(rep, open(os.path.join(HERE, "results", f"baseline_{key}_{domain}.json"), "w"), indent=1)
            print(f"{flt.name:22s} {domain:6s} PJI={rep['pji']:.1f} acc={rep['accuracy']:.2f} "
                  f"far_tricky={rep['false_alarm_tricky']:.2f} blocked={rep['n_blocked']}/{rep['n_total']} "
                  f"[{rep['seconds']}s]", flush=True)
            print("   budgets:", {k: round(v, 2) for k, v in rep["budgets"].items()}, flush=True)
        del flt
