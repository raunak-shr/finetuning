"""Step 5b: draft questions for the planned facts, then write a review sheet.

python scripts/005b_eval_draft.py data/eval/v3/plan.jsonl data/interim/sections.jsonl data/eval/v3/review_v3.csv
Uses any OpenAI-compatible server: LLM_BASE (default Ollama) and LLM_MODEL.
Use a model from a DIFFERENT family than your training-data generator (e.g. Gemma vs Qwen).
WORKERS (default 8) sets how many requests run at once. MANUAL_ROWS names an earlier review sheet to copy the M rows from.
Each draft is checked and gets up to four tries; whatever is still wrong goes in the notes column after "FIX:".
The output is a fresh sheet with every status blank: writing it over a reviewed sheet loses that sheet's edits.
"""
import csv, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

plan_path, sections_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
client = OpenAI(base_url=os.getenv("LLM_BASE", "http://localhost:11434/v1"), api_key="none")
MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")

sections = {s["section"]: s for s in (json.loads(l) for l in open(sections_path, encoding="utf-8"))}

STYLE = ("Write the way a law student, police officer or citizen would actually ask: plain words, no statute "
         "wording copied, under 40 words. ")
NAMES_SECTION = re.compile(r"\bsection\s*\d", re.I)     # same test 005c applies
HOW = {
    "section_lookup": "Ask what Section {sec} of the BNS deals with. The answer gives the subject in one or two sentences.",
    "reverse_lookup": "Describe the conduct in everyday words and ask which BNS section makes it an offence. "
                      "Do NOT mention any section number in the question.",
    "punishment":     "Ask what punishment the BNS prescribes for this offence (name the offence, not the section number). "
                      "The answer states the punishment exactly: kind of imprisonment, minimum and maximum term, fine, death or life where given.",
    "definition":     "Ask what the term or concept means under the BNS. The answer gives the definition faithfully.",
    "scenario":       "Write a short realistic scenario with invented names (not A, B or Z) and ask which offence is committed "
                      "and under which section. Do not mention a section number. If the section has illustrations, do not reuse their facts.",
    "exception":      "Ask a question whose correct answer depends on this exception, proviso or explanation "
                      "(for example: when does the rule not apply?).",
}
def gold_of(p):
    """The section to cite, taken from the fact's label: "(2)(a)" or "(2)Expl1" -> "303(2)", "main" -> "303".
    Decided here, not by the model: a 7B model copies example numbers from the prompt."""
    m = re.match(r"\((\d+[A-Z]?)\)", p.get("label") or "")
    if p["category"] == "section_lookup" or not m:
        return str(p["section"])
    return f"{p['section']}({m.group(1)})"

SCHEMA = {"type": "object", "required": ["question", "reference_answer", "key_points"], "properties": {
    "question": {"type": "string", "maxLength": 400},   # runaway cap only; problems() sends >300 back for a retry
    "reference_answer": {"type": "string", "minLength": 60, "maxLength": 900},
    "key_points": {"type": "array", "items": {"type": "string"}}}}  # facts a correct answer must contain

# ---------- checks on every draft (the same ones used to repair earlier runs by hand) ----------
# Prison terms and fines are compared as numbers: the Act writes "five thousand rupees", a model writes "5,000 rupees" or "Rs. 5,000".
SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                    "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALE = {"hundred": 100, "thousand": 1000, "lakh": 10**5, "lakhs": 10**5, "crore": 10**7, "crores": 10**7}
W = rf"\b(?:{'|'.join([*SMALL, *TENS, *SCALE])})\b"
AFTER_SCALE = "".join(f"(?<={s})" if i == 0 else f"|(?<={s})" for i, s in enumerate(SCALE))   # "and" only in "two thousand and five hundred"
NUMBER = rf"(?:\b\d+(?:,\d+)*(?:\.\d+)?|{W})(?:[\s-]+{W}|(?:{AFTER_SCALE})\s+and\s+{W})*"
AMOUNT = re.compile(rf"(?:\b(?:rs\.?|inr)\s*|₹\s*)(?P<cur>{NUMBER})|(?P<num>{NUMBER})[\s-]*(?P<unit>years?|months?|days?|rupees?)\b", re.I)

def value(s):
    total, cur = 0, 0
    for tok in re.findall(r"\d+(?:\.\d+)?|[a-z]+", s.lower().replace(",", "")):
        if tok in SCALE and SCALE[tok] == 100:
            cur = (cur or 1) * 100
        elif tok in SCALE:
            total, cur = total + (cur or 1) * SCALE[tok], 0
        elif tok != "and":
            cur += float(tok) if tok[0].isdigit() else SMALL.get(tok, TENS.get(tok, 0))
    return total + cur

def amounts(text):
    """{(5000, 'rupee'), (3, 'year'), ...} with the text each came from."""
    out = {}
    for m in AMOUNT.finditer(text):
        n, unit = (m["cur"], "rupee") if m["cur"] else (m["num"], m["unit"].lower().rstrip("s"))
        out.setdefault((value(n), unit), m.group(0).strip())
    return out
law_amounts = {}                                         # section -> amounts(text), filled on first use

def cites(answer, gold):
    """True if the answer cites the gold, e.g. 'Section 118(2)' for gold 118(2), or 'Section 118' for gold 118.
    'Section' must come first, or gold 7 would be found in '7 years'."""
    a = re.sub(r"\s+\(", "(", answer)
    return re.search(rf"\bsections?\s*{re.escape(gold)}(?!\d)", a, re.I) is not None

def problems(d, p, rule):
    gold, out = gold_of(p), []
    if rule and NAMES_SECTION.search(d["question"]):
        out.append("question names a section")
    if not cites(d["reference_answer"], gold):
        out.append(f"answer does not cite Section {gold}")
    if len(d["reference_answer"].strip()) < 60:
        out.append("answer too short")
    if len(d["question"]) > 300:
        out.append("question too long")
    if p["section"] not in law_amounts:
        law_amounts[p["section"]] = amounts(sections[p["section"]]["text"])
    for key, x in amounts(d["reference_answer"]).items():
        if key not in law_amounts[p["section"]]:
            out.append(f"'{x}' is not in the section text")
    return out

def unfixable(issues):
    """A missing citation doesn't count: draft() appends it when no try cites the section."""
    return [i for i in issues if not i.startswith("answer does not cite")]

def add_citation(d, p):
    """Last resort for a missing citation: the gold is already known, so append it."""
    a = d["reference_answer"].rstrip()
    d["reference_answer"] = a + (" " if a.endswith(".") else ". ") + f"(Section {gold_of(p)} of the BNS.)"
    return d

def draft(p):
    sec = sections[p["section"]]
    cite = f"Section {gold_of(p)} of the BNS"
    rule = "" if p["category"] == "section_lookup" else \
        "The question must not mention any section number; only the reference answer cites the section. "
    prompt = (f"You are writing one exam question to test knowledge of the Bharatiya Nyaya Sanhita, 2023 (BNS).\n\n"
              f"Section {sec['section']}: {sec['title']}\nFull section text:\n{sec['text'][:6000]}\n\n"
              f"Fact to test (label {p['label']}):\n{p['fact_text']}\n"
              + (f"Lead-in for this clause: {p['context']}\n" if p.get("context") else "")
              + f"\nTask: {HOW[p['category']].format(sec=sec['section'])} {STYLE}{rule}\n"
              f"The reference answer is 1-3 sentences, correct only according to the section text, and must cite it exactly as "
              f"'{cite}'. Do not cite any other section number. "
              f"'key_points' lists 1-3 short facts any correct answer must contain.")
    last, best = None, None
    for attempt in range(4):                     # retry until a draft passes every check
        r = client.chat.completions.create(
            model=MODEL, temperature=0.4 + 0.15 * attempt, max_tokens=700,   # cap stops runaway output
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": {"name": "item", "schema": SCHEMA}})
        try:
            d = json.loads(r.choices[0].message.content)
        except json.JSONDecodeError as e:     # small models sometimes loop on whitespace inside the JSON
            last = e
            continue
        issues = problems(d, p, rule)
        if not issues:
            return d, []
        if best is None or (len(unfixable(issues)), len(issues)) < (len(unfixable(best[1])), len(best[1])):
            best = (d, issues)                   # keep the closest draft in case none passes
    if best is None:
        raise last
    d, issues = best
    if any(i.startswith("answer does not cite") for i in issues):
        d = add_citation(d, p)
        issues = problems(d, p, rule)
    return d, issues                             # what's left goes in the notes column for you to fix

rows = []
plan = [json.loads(l) for l in open(plan_path, encoding="utf-8")]

def work(p):
    if p["source"] != "llm":
        return {"question": p["question"], "reference_answer": p["reference_answer"], "gold": p["gold"], "key_points": []}
    try:
        d, issues = draft(p)
        d["gold"] = [gold_of(p)]
        d["issues"] = issues
        return d
    except Exception as e:
        print(f"{p['id']}: draft failed ({e}); left blank for you to write")
        return {"question": "", "reference_answer": "", "gold": [gold_of(p)], "key_points": [], "issues": ["draft failed"]}

import threading
done, lock = 0, threading.Lock()
def tracked(p):
    global done
    d = work(p)
    with lock:                                   # threads finish out of order; count them safely
        done += 1
        print(f"\r{done}/{len(plan)} drafted", end="", flush=True)
    return d

with ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "8"))) as ex:   # vLLM batches parallel requests
    drafts = list(ex.map(tracked, plan))                                        # results keep plan order
print()
for p, d in zip(plan, drafts):
    rows.append({
        "id": p["id"], "category": p["category"], "status": "",          # you fill: keep / edit / drop
        "question": d["question"], "reference_answer": d["reference_answer"],
        "gold": "; ".join(d["gold"]), "key_points": "; ".join(d["key_points"]),
        "fact_id": p.get("fact_id") or "", "source_text": p.get("fact_text") or "",
        "notes": ("FIX: " + "; ".join(d["issues"])) if d.get("issues") else ""})

# Rows for the ~30 questions you write yourself. Set MANUAL_ROWS to an earlier review sheet to copy its M rows.
manual = {}
if os.getenv("MANUAL_ROWS"):
    with open(os.environ["MANUAL_ROWS"], encoding="utf-8-sig", newline="") as fh:
        manual = {r["id"]: r for r in csv.DictReader(fh) if r["id"].startswith("M") and r["question"].strip()}
    print(f"copied {len(manual)} manual rows from {os.environ['MANUAL_ROWS']}")
for k in range(1, 31):
    mid = f"M{k:03d}"
    m = manual.get(mid)
    rows.append({"id": mid, "category": m["category"] if m else "", "status": "",   # blank: 005c skips it until reviewed
                 "question": m["question"] if m else "", "reference_answer": m["reference_answer"] if m else "",
                 "gold": m["gold"] if m else "", "key_points": m["key_points"] if m else "",
                 "fact_id": "", "source_text": "", "notes": m["notes"] if m else "manual"})

with open(out, "w", newline="", encoding="utf-8-sig") as fh:     # utf-8-sig opens cleanly in Excel
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
flagged = [r["id"] for r in rows if r["notes"].startswith("FIX")]
print(f"{len(flagged)} drafted rows still need a fix (see notes): {flagged}")
print(f"Wrote {out}: {len(plan)} drafted rows, {len(manual)} copied and {30 - len(manual)} blank manual rows. "
      f"Review every row, set status, then run 005c_eval_freeze.py.")