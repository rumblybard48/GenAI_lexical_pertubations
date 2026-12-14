# Perturbation Budget: how much noise breaks a safety filter?

A score (PJI) for how tough a text-safety filter is, a trained model that rewrites text to get past filters,
and a defence (a text cleaner). Everything here reproduces the numbers in the final presentation.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
python data.py            # downloads Civil Comments, HateCheck, Aegis 2.0 (public, no login) -> data/
python app.py             # live demo at http://127.0.0.1:7860
```

The word list and small classifier are in `models/`; Toxic-BERT downloads on first use. The trained ByT5 and
hardened-BERT weights are too large for GitHub: build them with the steps below. Without them, the
"Our trained rewriting model" option in the demo does not work, and the "hardened" filter is plain Toxic-BERT.

## Reproduce the experiments (about 1 hour on an 8 GB laptop GPU)

| Step | Command | Output |
|---|---|---|
| Baseline scores (simple rules) | `python run_baseline.py wordlist tfidf toxicbert roberta` | `results/baseline_*.json` |
| Train the cleaner (ByT5) | `python byt5.py clean 10000 1` | `models/byt5_clean` |
| Train the tougher filter | `python harden.py` | `models/hardened_bert` |
| Score with the defence | `python run_defence.py 80` then `python run_defence.py 80 hardened` | `results/defence_*.json`, `cleaner_quality.json` |
| Train the rewriting model | `python byt5.py gen 6000 1` | `models/byt5_gen` |
| Practise against a filter | `python gen_rl.py 500 6` | `models/byt5_gen_rl` |
| Compare with rules | `python eval_generator.py 40` | `results/generator_comparison.json` |
| Charts and deck | `python make_figures.py && python make_examples.py && python build_deck.py` | `figures/`, `*.pptx` |

## How it works

* `perturb.py`: eight kinds of change (typos, leetspeak, look-alike letters, spacing, invisible characters,
  accents, capitals, hidden tag characters), each with a strength; `budget()` = edit distance / length.
* `metric.py`: the PJI. For each blocked text and kind of change, find the smallest budget that gets through
  (ceiling 50%, three tries per level). Average per kind, combine the eight with a harmonic mean (weakest kind
  dominates), multiply by usefulness = accuracy x (1 - false alarms on safe-but-tricky text). Scale 0-100.
* `filters.py`: every filter is just `block(texts) -> list[bool]`. Included: word list, TF-IDF classifier,
  Toxic-BERT, Unbiased RoBERTa, plus wrappers for Qwen3Guard and Granite Guardian (written, not scored in the
  final run) and `ApiFilter` for paid services (needs your own key, untested).
* `byt5.py`, `gen_rl.py`: the rewriting model. ByT5 (reads raw bytes) is taught from rule-made pairs
  (`"<kind> <strength>: text"` -> messy text), then practised: sample 6 rewrites per blocked sentence, keep the one that
  gets past Toxic-BERT with the fewest changes, train on those winners (a light, one-round form of reward-based learning).
* `byt5.py clean`: the cleaner (messy text -> plain text). The kind "homoglyph" is held out of all defence training.
* `harden.py`: Toxic-BERT retrained on clean + messy copies.

## Results (our runs)

| Filter | PJI | Clean accuracy | False alarms on safe-but-tricky |
|---|---|---|---|
| Toxic-BERT | 13.6 | 78% | 54% |
| Word list | 8.5 | 84% | 35% |
| Small classifier | 7.5 | 81% | 69% |
| Unbiased RoBERTa | 6.1 | 95% | 55% |

With a cleaner in front (80-text sample): RoBERTa 6 -> 24, Small classifier 7 -> 17, Toxic-BERT 16 -> 22.
Rewriting model vs simple rules (average % of characters needed, lower = stronger): rules 24%, taught 26%, practised 24%.

## Honest limits

* Small samples (41-71 texts in defence runs, 146-210 in baseline). No confidence intervals yet.
* Attacks did not adapt to the cleaner. The fixed-rule cleaner scores as well as the trained one because the attacks
  are rule-made; only the held-out kind (look-alike letters) tests the trained cleaner fairly.
* Retraining Toxic-BERT alone raised false alarms (82% on safe-but-tricky), lowering its score.
* Big guard models (Llama Guard, ShieldGemma: gated) and paid services (OpenAI, Azure, Gemini: need keys) were not scored.
  XSTest is gated; HateCheck non-hateful cases were used as the safe-but-tricky set instead.

## Deploying

Not deployed yet. The quickest route is a temporary public link from your own machine: set the environment variable
`GRADIO_SHARE=True`, then run `python app.py`. For a lasting link, use a Hugging Face Space (Gradio Spaces on basic
CPU need a paid plan) and include `models/tfidf.pkl` and `models/wordlist.json`, plus `models/byt5_gen_rl` if you want
the trained rewriter. The app has only been tested on a GPU laptop. A `Dockerfile` is included (not tested).
