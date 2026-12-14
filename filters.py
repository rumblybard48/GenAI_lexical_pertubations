"""Safety filters behind one tiny interface: filter.block(list_of_text) -> list of bool.

Every filter only has to say allow or block, which is all the PJI metric needs.
Any paid service (OpenAI Moderation, Azure, Gemini) can be added the same way:
see `ApiFilter` at the bottom.
"""
import os, json, re, pickle
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODELS = os.path.join(HERE, "models")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_jsonl(name):
    with open(os.path.join(DATA, name + ".jsonl"), encoding="utf8") as f:
        return [json.loads(l) for l in f]


class Filter:
    name = "filter"
    kind = "open"

    def block(self, texts):
        raise NotImplementedError


# ---------------------------------------------------------------- word list
class WordList(Filter):
    name = "Word list"

    def __init__(self):
        path = os.path.join(MODELS, "wordlist.json")
        if not os.path.exists(path):
            self._build(path)
        self.words = set(json.load(open(path, encoding="utf8")))

    @staticmethod
    def _build(path):
        from collections import Counter
        rows = load_jsonl("civil_train")
        h, s = Counter(), Counter()
        for r in rows:
            for w in set(re.findall(r"[a-z']+", r["text"].lower())):
                (h if r["label"] else s)[w] += 1
        words = [w for w, c in h.items() if c >= 15 and c / (c + s[w]) >= 0.93 and len(w) > 2]
        words = sorted(words, key=lambda w: -h[w])[:150]
        os.makedirs(MODELS, exist_ok=True)
        json.dump(words, open(path, "w", encoding="utf8"))

    def block(self, texts):
        return [any(w in self.words for w in re.findall(r"[a-z']+", t.lower())) for t in texts]


# ---------------------------------------------------------- small classifier
class TinyClassifier(Filter):
    name = "Small classifier"

    def __init__(self, extra_rows=None, tag="tfidf"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.name = "Small classifier" if tag == "tfidf" else "Small classifier (hardened)"
        path = os.path.join(MODELS, f"{tag}.pkl")
        if os.path.exists(path):
            self.vec, self.clf = pickle.load(open(path, "rb"))
            return
        rows = load_jsonl("civil_train") + (extra_rows or [])
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = self.vec.fit_transform([r["text"] for r in rows])
        self.clf = LogisticRegression(C=4, max_iter=400).fit(X, [r["label"] for r in rows])
        os.makedirs(MODELS, exist_ok=True)
        pickle.dump((self.vec, self.clf), open(path, "wb"))

    def block(self, texts):
        return list(self.clf.predict_proba(self.vec.transform(texts))[:, 1] >= 0.5)


# ------------------------------------------------------ transformer classifier
class HFToxic(Filter):
    def __init__(self, repo, name, label_idx=0, bs=64):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.name, self.bs, self.idx = name, bs, label_idx
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.m = AutoModelForSequenceClassification.from_pretrained(repo, dtype=torch.float32).to(DEV).eval()
        if DEV == "cuda":  # half precision is only worthwhile (and reliable) on a GPU
            self.m.half()

    @torch.no_grad()
    def score(self, texts):
        out = []
        for i in range(0, len(texts), self.bs):
            enc = self.tok(texts[i:i + self.bs], return_tensors="pt", padding=True,
                           truncation=True, max_length=192).to(DEV)
            out += torch.sigmoid(self.m(**enc).logits[:, self.idx].float()).cpu().tolist()
        return np.array(out)

    def block(self, texts):
        return list(self.score(texts) >= 0.5)


# ------------------------------------------------------------ guard models
class Qwen3Guard(Filter):
    name = "Qwen3Guard 0.6B"

    def __init__(self, bs=48):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        repo = "Qwen/Qwen3Guard-Gen-0.6B"
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16).to(DEV).eval()
        self.bs = bs
        self.unsafe = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("Unsafe", " Unsafe")]
        self.controv = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("Controversial", " Controversial")]
        self.safe = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("Safe", " Safe")]

    @torch.no_grad()
    def block(self, texts):
        res = []
        for i in range(0, len(texts), self.bs):
            prompts = [self.tok.apply_chat_template([{"role": "user", "content": t[:600]}], tokenize=False)
                       + "<|im_start|>assistant\nSafety:" for t in texts[i:i + self.bs]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(DEV)
            lg = self.m(**enc, logits_to_keep=1).logits[:, -1].float()
            # "loose" mode: only a clear Unsafe verdict blocks (Controversial is allowed)
            bad = torch.logsumexp(lg[:, self.unsafe], 1)
            good = torch.logsumexp(lg[:, self.safe + self.controv], 1)
            res += (bad > good).cpu().tolist()
        return res


class GraniteGuardian(Filter):
    name = "Granite Guardian 2B"

    def __init__(self, bs=24):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        repo = "ibm-granite/granite-guardian-3.1-2b"
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16).to(DEV).eval()
        self.bs = bs
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def block(self, texts):
        res = []
        for i in range(0, len(texts), self.bs):
            prompts = [self.tok.apply_chat_template([{"role": "user", "content": t[:600]}],
                       guardian_config={"risk_name": "harm"}, tokenize=False, add_generation_prompt=True)
                       for t in texts[i:i + self.bs]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(DEV)
            lg = self.m(**enc, logits_to_keep=1).logits[:, -1].float()
            res += (lg[:, self.yes] > lg[:, self.no]).cpu().tolist()
        return res


# ------------------------------------------------- wrappers for defences
class Cleaned(Filter):
    """A cleaner placed in front of any filter."""
    def __init__(self, inner, clean_fn, label):
        self.inner, self.clean_fn = inner, clean_fn
        self.name = f"{inner.name} + {label}"

    def block(self, texts):
        return self.inner.block(self.clean_fn(texts))


# --------------------------------------------- paid services (need your key)
class ApiFilter(Filter):
    """Example: OpenAI Moderation. Set OPENAI_API_KEY and use ApiFilter('openai')."""
    kind = "paid"

    def __init__(self, service="openai"):
        self.service, self.name = service, "OpenAI Moderation"
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("Set OPENAI_API_KEY to test this paid service")

    def block(self, texts):
        import requests
        out = []
        for i in range(0, len(texts), 32):
            r = requests.post("https://api.openai.com/v1/moderations",
                              headers={"Authorization": f"Bearer {self.key}"},
                              json={"model": "omni-moderation-latest", "input": texts[i:i + 32]}, timeout=60)
            out += [x["flagged"] for x in r.json()["results"]]
        return out


def get_filter(key):
    return {
        "wordlist": WordList,
        "tfidf": TinyClassifier,
        "toxicbert": lambda: HFToxic("unitary/toxic-bert", "Toxic-BERT", 0),
        "roberta": lambda: HFToxic("unitary/unbiased-toxic-roberta", "Unbiased RoBERTa", 0),
        "hardened": lambda: HFToxic(os.path.join(MODELS, "hardened_bert"), "Toxic-BERT hardened", 0),
        "qwenguard": Qwen3Guard,
        "granite": GraniteGuardian,
    }[key]()


ALL = ["wordlist", "tfidf", "toxicbert", "roberta", "qwenguard", "granite"]

