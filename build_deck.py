"""Build the final presentation from the measured results.  python build_deck.py"""
import os, json
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")


def J(name, default=None):
    p = os.path.join(R, name)
    return json.load(open(p, encoding="utf8")) if os.path.exists(p) else default


NAVY, AMBER, TEAL, RED, SLATE = "1E2330", "D9892B", "2A8C82", "C8553D", "5B6B8C"
GREY, LIGHT, WHITE, MID = "4A5366", "F1F3F6", "FFFFFF", "AEB6C4"
HEAD, BODY = "Cambria", "Calibri"
rgb = lambda h: RGBColor.from_string(h)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
LAYOUT = prs.slide_layouts[5]  # title only
_n = [0]


def bg(slide, color):
    f = slide.background.fill
    f.solid(); f.fore_color.rgb = rgb(color)


def text(slide, x, y, w, h, paras, size=16, color=NAVY, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space=4):
    """paras: str | list of (str | list of (text, {opts}))"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str): paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run(); r.text = t
            r.font.name = o.get("font", font); r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold); r.font.italic = o.get("italic", False)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=None, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line: s.line.color.rgb = rgb(line); s.line.width = Pt(1)
    else: s.line.fill.background()
    s.shadow.inherit = False
    return s


def num(slide, x, y, n, color=AMBER, d=0.42, size=16):
    c = box(slide, x, y, d, d, color, MSO_SHAPE.OVAL)
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n); r.font.size = Pt(size); r.font.bold = True; r.font.name = BODY
    r.font.color.rgb = rgb(WHITE)
    return c


def new(title, dark=False, notes=""):
    s = prs.slides.add_slide(LAYOUT)
    _n[0] += 1
    bg(s, NAVY if dark else WHITE)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.3), Inches(9), Inches(0.85)
    tf = t.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.text = title
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    for r in p.runs:
        r.font.name = HEAD; r.font.size = Pt(28); r.font.bold = True
        r.font.color.rgb = rgb(WHITE if dark else NAVY)
    text(s, 9.0, 5.25, 0.5, 0.25, str(_n[0]), size=10, color=MID if dark else SLATE, align=PP_ALIGN.RIGHT, name="Slide number")
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def pic(slide, name, x, y, w=None, h=None):
    p = os.path.join(FIG, name)
    if not os.path.exists(p):
        box(slide, x, y, w or 4, h or 3, LIGHT)
        text(slide, x + 0.2, y + 0.2, (w or 4) - 0.4, 0.5, f"(missing figure {name})", size=12, color=RED)
        return
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    slide.shapes.add_picture(p, Inches(x), Inches(y), **kw)


def diffruns(orig, new, base=WHITE):
    """Runs for `new` with every changed character shown in amber, so look-alike swaps are visible."""
    import difflib
    runs = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, orig, new, autojunk=False).get_opcodes():
        seg = new[b0:b1]
        if not seg:
            continue
        runs.append((seg, {"color": base} if op == "equal" else {"color": AMBER, "bold": True}))
    return runs


def stat(slide, x, y, w, big, small, color=TEAL, fill=LIGHT, bigsize=34):
    box(slide, x, y, w, 1.15, fill)
    text(slide, x + 0.15, y + 0.1, w - 0.3, 0.55, big, size=bigsize, color=color, bold=True, font=HEAD)
    text(slide, x + 0.15, y + 0.68, w - 0.3, 0.45, small, size=12, color=GREY)


# ------------------------------------------------------------------ data
base = {k: J(f"baseline_{k}_civil.json") for k in ("wordlist", "tfidf", "toxicbert", "roberta")}
dfn = {n: J(f"defence_{n}.json") for n in ("toxicbert_none", "toxicbert_rule", "toxicbert_byt5", "roberta_none", "roberta_rule",
                                           "roberta_byt5", "tfidf_none", "tfidf_rule", "tfidf_byt5", "hardened_none")}
cq = J("cleaner_quality.json", {})
gc = J("generator_comparison.json")
ex = J("examples.json", {})
gl = J("gen_rl_round1.json", {})
P = lambda r: f"{r['pji']:.0f}"

# ------------------------------------------------------------------ 1 title
s = new("", dark=True, notes="(10 s) Welcome. We will skip the motivation and go straight to the problem, what we built, and what we measured.")
s.shapes.title.text_frame.text = ""
text(s, 0.7, 1.35, 8.6, 1.6, "How much noise breaks a safety filter?", size=44, color=WHITE, bold=True, font=HEAD, name="Deck title")
text(s, 0.7, 3.05, 8.6, 0.5, "A score for how tough a filter is, a model that attacks it, and a defence that helps", size=20, color=AMBER)
text(s, 0.7, 4.5, 8.6, 0.4, "Generative AI course  ·  Final presentation", size=14, color=MID)
s.shapes[-1].name = "Course line"

# ------------------------------------------------------------------ 2 problem
s = new("The problem: nobody can say how tough a filter is",
        notes="(45 s) Problem statement only. Each past study used its own attack and its own way of counting success, so results cannot be compared. We want ONE number: how many characters must change before a filter lets a blocked text through. Three questions guide the project.")
text(s, 0.5, 1.25, 9, 0.8, "A safety filter blocks harmful text. Change a few characters and it may let the same text through. "
     "Today every study counts this differently, so two filters can't be compared.", size=18, color=GREY)
qs = [("How little change is enough?", "The smallest share of a text we must edit before the filter stops blocking it."),
      ("Which kinds of change work?", "Typos, look-alike letters, invisible characters... which one is each filter weakest to?"),
      ("Can we fix it?", "Without retraining every filter, can a cleaning step and a tougher filter close the gap?")]
for i, (h, b) in enumerate(qs):
    x = 0.5 + i * 3.05
    box(s, x, 2.5, 2.85, 2.35, LIGHT)
    num(s, x + 0.2, 2.7, i + 1, [AMBER, TEAL, RED][i])
    text(s, x + 0.2, 3.3, 2.45, 0.7, h, size=18, bold=True, font=HEAD)
    text(s, x + 0.2, 3.95, 2.45, 0.9, b, size=14, color=GREY)

# ------------------------------------------------------------------ 3 promised vs delivered
s = new("What we promised, and what we delivered",
        notes="(60 s) Walk down the list. Everything in the first presentation's flowchart is built and run. One change and one next step: a dataset that needed a login was swapped for HateCheck. Scoring the big guard models and paid services is our future scope: the code to plug them in is written (ApiFilter and the guard wrappers), and running them needs access approval or paid keys.")
rows = [("Tool that sends text to many filters", "Built", "Word list, small classifier, Toxic-BERT, RoBERTa", TEAL),
        ("Eight kinds of change", "Built", "Typos, leetspeak, look-alikes, spacing, invisible, accents, capitals, hidden tags", TEAL),
        ("PJI score (0 to 100)", "Built", "Budget search + weakest-link average + usefulness scaling", TEAL),
        ("Trained rewriting model", "Built", "ByT5 taught on examples, then practised against a real filter", TEAL),
        ("Cleaner + tougher filter", "Built", "Trained cleaner; Toxic-BERT retrained on messy text", TEAL),
        ("Three datasets", "Built", "Civil Comments, HateCheck, Aegis 2.0 (XSTest needs login, swapped for HateCheck)", AMBER),
        ("Big guard models, paid services", "Future", "Next step: plug-ins are written; scoring them needs access approval or paid keys", SLATE)]
y = 1.2
for a, st, b, col in rows:
    box(s, 0.5, y, 9, 0.52, LIGHT)
    text(s, 0.7, y + 0.13, 3.1, 0.3, a, size=14, bold=True)
    st = "Changed" if col == AMBER else st
    c = box(s, 3.9, y + 0.1, 0.95, 0.32, col)
    text(s, 3.9, y + 0.13, 0.95, 0.3, st, size=12, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, 5.0, y + 0.07, 4.4, 0.42, b, size=11, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.58

# ------------------------------------------------------------------ 4 how the score works
s = new("How the score works",
        notes="(60 s) Take a text the filter blocks. Change characters little by little until the filter lets it through. The share of characters we had to change is that text's budget. Average per kind of change, then combine the eight kinds with a harmonic mean, which is dominated by the weakest kind, because an attacker needs only one way in. Finally multiply by usefulness so a filter that blocks everything cannot win.")
steps = [("Find the breaking point", "Change more and more characters of a blocked text until the filter lets it through."),
         ("Count the cost", "Cost = share of characters changed. Never broken? It counts as the 50% ceiling."),
         ("Weakest kind decides", "Combine the eight kinds so the lowest one dominates: an attacker needs only one way in."),
         ("Reward usefulness", "Multiply by accuracy and by (1 - false alarms), so blocking everything scores zero.")]
for i, (h, b) in enumerate(steps):
    x = 0.5 + i * 2.28
    box(s, x, 1.3, 2.1, 2.2, LIGHT)
    num(s, x + 0.15, 1.45, i + 1, [AMBER, AMBER, AMBER, TEAL][i], d=0.38, size=14)
    text(s, x + 0.15, 1.95, 1.8, 0.55, h, size=15, bold=True, font=HEAD)
    text(s, x + 0.15, 2.5, 1.8, 1.0, b, size=12, color=GREY)
box(s, 0.5, 3.7, 9, 1.5, NAVY)
rx = ex.get("rules", {}).get("homoglyph")
tx = ex.get("text", "")
if rx:
    text(s, 0.75, 3.8, 8.5, 0.3, "A real example from our test run (Toxic-BERT). The swapped letter looks identical, so it is highlighted.", size=12, color=AMBER, bold=True)
    text(s, 0.75, 4.15, 8.5, 0.3, [[("Blocked:  ", {"color": MID}), (tx, {"color": WHITE})]], size=14)
    text(s, 0.75, 4.5, 8.5, 0.3, [[(f"Let through after changing {rx[0]*100:.0f}% of the characters:  ", {"color": MID})] + diffruns(tx, rx[1])], size=14)
else:
    text(s, 0.75, 4.1, 8.5, 0.5, "Score = 100 x weakest-link average of the eight budgets / 50% x usefulness", size=16, color=WHITE)

# ------------------------------------------------------------------ 5 what we tested
s = new("What we tested on",
        notes="(45 s) Four filters from simple to modern: a word list and a small classifier we built, and two public BERT-family toxicity models. 'Safe but tricky' text, from HateCheck, checks that a filter is not simply blocking everything. Everything runs on one laptop GPU.")
box(s, 0.5, 1.2, 4.4, 3.75, LIGHT)
text(s, 0.7, 1.35, 4, 0.4, "Four filters", size=20, bold=True, font=HEAD)
fl = [("Word list", "blocks 150 known bad words"), ("Small classifier", "word counts + logistic regression"),
      ("Toxic-BERT", "public deep-learning model"), ("Unbiased RoBERTa", "larger public model")]
for i, (a, b) in enumerate(fl):
    yy = 1.95 + i * 0.7
    num(s, 0.7, yy, i + 1, SLATE, d=0.36, size=13)
    text(s, 1.25, yy - 0.02, 3.5, 0.3, a, size=15, bold=True)
    text(s, 1.25, yy + 0.27, 3.5, 0.3, b, size=12, color=GREY)
box(s, 5.1, 1.2, 4.4, 3.75, LIGHT)
text(s, 5.3, 1.35, 4, 0.4, "Three datasets", size=20, bold=True, font=HEAD)
ds = [("Civil Comments", "12,000 real comments to train; 1,200 held back to test"),
      ("HateCheck", "1,165 safe-but-tricky sentences to catch trigger-happy filters"),
      ("Aegis 2.0", "8,000 real prompts sent to AI models, used to train the cleaner and rewriter")]
for i, (a, b) in enumerate(ds):
    yy = 1.95 + i * 0.95
    num(s, 5.3, yy, i + 1, TEAL, d=0.36, size=13)
    text(s, 5.85, yy - 0.02, 3.5, 0.3, a, size=15, bold=True)
    text(s, 5.85, yy + 0.27, 3.5, 0.6, b, size=12, color=GREY)

# ------------------------------------------------------------------ 6 ranking
s = new("Result 1: every filter gives way after a small edit",
        notes="(60 s) All four filters score below 15 out of 100. The most accurate filter, RoBERTa at 95 percent, is the easiest to break: accuracy is not robustness. The word list and small classifier are cheap and weak. Toxic-BERT scores best here, but notice on the next slide why.")
pic(s, "ranking.png", 0.5, 1.2, w=5.6)
if all(base.values()):
    stat(s, 6.4, 1.2, 3.1, f"{base['toxicbert']['pji']:.0f} / 100", "best score: Toxic-BERT. Nothing comes close to 100", AMBER)
    stat(s, 6.4, 2.5, 3.1, f"{base['roberta']['accuracy']*100:.0f}%", f"RoBERTa's clean accuracy, yet it scores just {base['roberta']['pji']:.0f}", RED)
    far = [base[k]["false_alarm_tricky"] for k in base]
    stat(s, 6.4, 3.8, 3.1, f"{min(far)*100:.0f}-{max(far)*100:.0f}%", "of safe-but-tricky sentences wrongly blocked", SLATE)

# ------------------------------------------------------------------ 7 blind spots
s = new("Result 2: each filter has its own blind spot",
        notes="(60 s) Green means the filter needed many edits, red means few. Look at Toxic-BERT: it ignores hidden characters, accents and capitals, because its tokenizer lowercases and strips them. But look-alike letters and leetspeak get through at around 10 percent. The word list and classifier ignore capitals but nothing else. The weakest column is what the score counts, which is the whole point of the harmonic mean.")
pic(s, "heatmap.png", 1.0, 1.05, w=8.0)
text(s, 0.5, 4.5, 4.4, 0.9, [
    [("Toxic-BERT ", {"bold": True}), ("shrugs off hidden characters, accents and capitals (it strips them first) but not look-alikes: 8%.", {})],
    [("RoBERTa ", {"bold": True}), ("breaks to everything at 6-10%.", {})]], size=13, color=GREY, space=5)
text(s, 5.1, 4.5, 4.4, 0.9, [
    [("Capital letters ", {"bold": True}), ("are the one change simple filters ignore.", {})],
    [("Lesson: ", {"bold": True, "color": AMBER}), ("one strong spot doesn't help. The weakest kind sets the score.", {})]], size=13, color=GREY, space=5)

# ------------------------------------------------------------------ 8 generator: how it works
ge = ex.get("byt5_gen_rl") or ex.get("byt5_gen") or {}
s = new("The rewriting model: how it works",
        notes="(90 s) This is our generative model. Rules can only do what we wrote down. So we trained ByT5, which reads raw bytes rather than words, so it can see look-alike and invisible characters. Step 1: rules make 6,000 messy copies of real sentences, each tagged with the kind and strength. Step 2: ByT5 is taught to produce the messy version from the clean one plus that instruction. Step 3: practice. For 500 sentences, the model writes 6 rewrites each and we test them against Toxic-BERT. We keep the rewrite that got past the filter with the fewest changed characters, and train on those winners. That is reward by trial and error: reward for getting through, with fewer changes better. Step 4: every rewrite is costed by real edit distance and capped at 50 percent, so it stays readable. Code: byt5.py and gen_rl.py.")
cards = [("Make practice pairs", "Rules damage 6,000 real sentences in 8 ways at different strengths. Pair = clean + instruction in, messy out."),
         ("Teach ByT5", "ByT5 reads raw bytes, so it can see look-alike and invisible characters. Input: \"look-alike 0.2: <sentence>\"."),
         ("Practise on a real filter", "Write 6 rewrites per blocked sentence. Keep the one that gets through with the fewest changes. Train on those winners."),
         ("Measure the cost", "Cost = real count of changed characters, capped at 50%, so the text stays readable.")]
for i, (h, b) in enumerate(cards):
    x = 0.5 + i * 2.28
    box(s, x, 1.2, 2.1, 2.55, LIGHT)
    num(s, x + 0.15, 1.33, i + 1, [SLATE, AMBER, TEAL, SLATE][i], d=0.38, size=14)
    text(s, x + 0.15, 1.8, 1.8, 0.55, h, size=14, bold=True, font=HEAD)
    text(s, x + 0.15, 2.3, 1.82, 1.4, b, size=12, color=GREY)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.11), Inches(2.3), Inches(0.16), Inches(0.22))
        a.fill.solid(); a.fill.fore_color.rgb = rgb(MID); a.line.fill.background(); a.shadow.inherit = False
box(s, 0.5, 3.95, 9, 1.05, NAVY)
gx = (ge.get("homoglyph") or ge.get("leet") or ge.get("typo"))
if gx:
    kind = "homoglyph" if ge.get("homoglyph") else ("leet" if ge.get("leet") else "typo")
    text(s, 0.75, 4.03, 8.5, 0.3, f"A real rewrite from our trained model (kind: {kind}, got past Toxic-BERT). Changed letters highlighted.", size=12, color=AMBER, bold=True)
    text(s, 0.75, 4.35, 8.5, 0.3, [[("In:   ", {"color": MID}), (ex.get("text", ""), {"color": WHITE})]], size=13)
    text(s, 0.75, 4.65, 8.5, 0.3, [[(f"Out ({gx[0]*100:.0f}% changed):   ", {"color": MID})] + diffruns(ex.get("text", ""), gx[1])], size=13)
else:
    text(s, 0.75, 4.2, 8.5, 0.6, "Why bytes? Normal models chop text into word pieces and never see a look-alike or invisible character. ByT5 sees every one.", size=14, color=WHITE)

# ------------------------------------------------------------------ 9 generator vs rules
s = new("Rewriting model against the simple-rule baseline",
        notes="(60 s) Fair comparison: same held-out sentences, same filters, same number of tries (2 per level). Lower bar means the attacker needs fewer changed characters, so a stronger attack. SFT is the model after teaching only; Practised is after practising against Toxic-BERT. Note that the practising used Toxic-BERT only, so RoBERTa and the small classifier test whether it transfers.")
pic(s, "generator.png", 0.5, 1.2, w=6.0)
if gc:
    def avg(att, field):
        v = [r[field] for r in gc.values() if r["attacker"] == att]
        return sum(v) / len(v) if v else None
    ss, pp = avg("SFT generator", "mean_budget"), avg("Practised generator", "mean_budget")
    tb_r = gc["toxicbert|Rules"]["mean_break"]; tb_p = gc["toxicbert|Practised generator"]["mean_break"]
    stat(s, 6.75, 1.2, 2.75, f"{ss*100:.0f}% to {pp*100:.0f}%", "avg % changed: taught vs practised (lower = stronger)", TEAL, bigsize=28)
    stat(s, 6.75, 2.5, 2.75, f"{tb_p*100:.0f}% vs {tb_r*100:.0f}%", "texts that got past Toxic-BERT: practised model vs simple rules", AMBER, bigsize=28)
    text(s, 6.75, 3.8, 2.75, 1.2, [[("Honest read: ", {"bold": True, "color": RED}),
         ("practising helped on all three filters and matched the rules on the filter it practised on, but rules still win on the other two.", {})]],
         size=12, color=GREY)

# ------------------------------------------------------------------ 10 defence
s = new("Defence: clean the text first, then filter",
        notes="(75 s) The defence has two parts. A cleaner (another ByT5, trained to turn messy text back into plain text) sits in front of any filter, so it protects filters we cannot retrain. We held one kind of change, look-alike letters, out of all defence training, and the cleaner still recovered it. Scores rise for every filter, RoBERTa about four times. Honest points: typos are still the weak spot after cleaning; and the fixed-rule cleaner matches ours here because the attacks were made by similar rules, so our test favours it. The learned cleaner is the one that handled the unseen kind.")
pic(s, "defence.png", 0.5, 1.2, w=5.9)
d = dfn
if d["roberta_none"] and d["roberta_byt5"]:
    stat(s, 6.6, 1.2, 2.9, f"{P(d['roberta_none'])} to {P(d['roberta_byt5'])}", "RoBERTa score with our cleaner in front", TEAL, bigsize=30)
    hg = cq.get("homoglyph", {})
    if hg:
        stat(s, 6.6, 2.5, 2.9, f"{hg['before']*100:.0f}% to {hg['after_learned']*100:.0f}%", "look-alike damage left after cleaning (never seen in training)", AMBER, bigsize=30)
    hd = d.get("hardened_none")
    if hd:
        text(s, 0.5, 4.35, 5.9, 0.9, [[("Our retrained 'tougher' Toxic-BERT backfired on its own: ", {"bold": True, "color": RED}),
             (f"it resisted leetspeak and look-alikes longer, but wrongly blocked {hd['false_alarm_tricky']*100:.0f}% of safe-but-tricky sentences, so its score fell to {hd['pji']:.0f}.", {})]],
             size=12, color=GREY)
    cu = cq.get("clean_text_unchanged")
    if cu is not None:
        stat(s, 6.6, 3.8, 2.9, f"{cu*100:.0f}%", "of normal sentences pass through the cleaner untouched", SLATE, bigsize=30)

# ------------------------------------------------------------------ 11 how the course helped
s = new("GenAI concepts we used, and where",
        notes="(60 s) Map concepts to what we did. Tokenisation: why a word-piece model cannot see a look-alike letter and why we picked a byte-level model. Encoder-decoder transformers: ByT5 as generator and cleaner. Fine-tuning: both ByT5 models and the hardened filter start from pretrained models. Reward and feedback: practising against a filter. LLM safety and guardrails: the filters themselves. Evaluation: PJI, held-out kinds, and the usefulness penalty.")
items = [("Tokenisation", "How a model chops text into pieces",
          "Word-piece models cannot see look-alike or invisible characters, so we used ByT5, which reads raw bytes."),
         ("Encoder-decoder transformer", "Reads text, then writes new text",
          "ByT5 is both our attacker (plain to messy) and our cleaner (messy to plain)."),
         ("Fine-tuning", "Teach a pretrained model a new job",
          "ByT5 taught on 6,000 rule-made examples; Toxic-BERT retrained on messy text."),
         ("Learning from rewards", "Keep what worked, learn from it",
          "Generator writes 6 rewrites per sentence; the cheapest one that beats the filter becomes training data."),
         ("Sampling", "Ask the model for several different answers",
          "Several rewrites per sentence, then keep the best: this is how the generator finds weak spots."),
         ("Safety guardrails + evaluation", "Filters around AI, tested fairly",
          "We score the filters themselves, hold one kind of change out of training, and penalise false alarms.")]
hx = (0.5, 2.75, 5.0)
for x, w, label in ((hx[0], 2.1, "GenAI concept"), (hx[1], 2.1, "In plain words"), (hx[2], 4.5, "Where we used it")):
    text(s, x + 0.1, 1.1, w, 0.25, label.upper(), size=10, bold=True, color=SLATE)
for i, (h, plain, use) in enumerate(items):
    y = 1.4 + i * 0.62
    box(s, 0.5, y, 9.0, 0.55, LIGHT)
    box(s, 0.5, y, 0.08, 0.55, [AMBER, TEAL, SLATE][i % 3], shape=MSO_SHAPE.RECTANGLE)
    text(s, hx[0] + 0.2, y, 2.0, 0.55, h, size=12, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space=0)
    text(s, hx[1] + 0.1, y, 2.1, 0.55, plain, size=11, color=GREY, anchor=MSO_ANCHOR.MIDDLE, space=0)
    text(s, hx[2] + 0.1, y, 4.35, 0.55, use, size=11, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, space=0)

# ------------------------------------------------------------------ 12 demo + deployment
s = new("Live demo and how to use it",
        notes="(60 s) LIVE DEMO: run python app.py. Type a mild insult, pick Toxic-BERT, press the button: the table shows, per kind of change, the smallest share of characters that got through and an example. Tick 'Clean the text first' and run again to show the defence. Switch 'Who rewrites the text' to our trained model. Then mention reproducibility: one script rebuilds everything (README).")
box(s, 0.5, 1.2, 4.4, 3.8, LIGHT)
text(s, 0.7, 1.35, 4, 0.4, "Try it yourself", size=20, bold=True, font=HEAD)
text(s, 0.7, 1.9, 4.0, 3.0, [
    [("1  ", {"bold": True, "color": AMBER}), ("Type a harmful sentence", {})],
    [("2  ", {"bold": True, "color": AMBER}), ("Pick a filter and who rewrites: simple rules or our trained model", {})],
    [("3  ", {"bold": True, "color": AMBER}), ("See the smallest edit that gets through, for each of the 8 kinds", {})],
    [("4  ", {"bold": True, "color": AMBER}), ("Tick \"clean first\" to switch the defence on", {})]], size=14, color=GREY, space=10)
box(s, 5.1, 1.2, 4.4, 3.8, NAVY)
text(s, 5.3, 1.35, 4, 0.4, "Reproduce it", size=20, bold=True, font=HEAD, color=WHITE)
text(s, 5.3, 1.9, 4.0, 1.9, [
    [("pip install -r requirements.txt", {"font": "Courier New", "color": AMBER, "size": 12})],
    [("python data.py", {"font": "Courier New", "color": AMBER, "size": 12})],
    [("python run_baseline.py", {"font": "Courier New", "color": AMBER, "size": 12})],
    [("python app.py", {"font": "Courier New", "color": AMBER, "size": 12})]], size=12, color=WHITE, space=8)
text(s, 5.3, 3.55, 4.0, 1.3, [
    "Every number in this deck comes from a script in the repository.",
    [("Code and demo link: paste your repository link here", {"color": AMBER, "bold": True})]], size=12, color=MID, space=6)

# ------------------------------------------------------------------ 13 takeaways
s = new("What we found, and what we did not test", dark=True,
        notes="(45 s) Close. Three findings. Then be upfront about limits: small samples, attacks that do not adapt to the cleaner, no big guard models or paid services. Next steps are exactly those. Then Q&A.")
text(s, 0.5, 1.25, 4.3, 0.4, "Found", size=20, color=AMBER, bold=True, font=HEAD)
text(s, 0.5, 1.75, 4.3, 3.2, [
    "One number now compares very different filters.",
    "The most accurate filter was the easiest to break: accuracy is not robustness.",
    "A cleaner in front lifts every filter, and it handled a kind of change it never saw."], size=15, color=WHITE, space=12)
text(s, 5.2, 1.25, 4.3, 0.4, "Limits and next steps", size=20, color=AMBER, bold=True, font=HEAD)
text(s, 5.2, 1.75, 4.3, 3.2, [
    "Small test sets: 41-61 texts for the defence, 150-250 for the baseline.",
    "Attacks did not adapt to the cleaner. A smart attacker might.",
    "Big guard models and paid services are next: the plug-in exists, it needs access and keys.",
    "Typos still get through after cleaning, and retraining the filter alone raised false alarms."], size=13, color=MID, space=9)

prs.save(os.path.join(HERE, "perturbation-budget-final.pptx"))
print("saved", _n[0], "slides")
