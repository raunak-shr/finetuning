"""Step 5b: draft questions for the planned facts, then write a review sheet.

python scripts/005b_eval_draft.py data/eval/v2/plan.jsonl data/interim/sections.jsonl data/eval/v2/review_v2.csv
Uses any OpenAI-compatible server: LLM_BASE (default Ollama) and LLM_MODEL.
Use a model from a DIFFERENT family than your training-data generator (e.g. Gemma vs Qwen).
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
    "question": {"type": "string", "maxLength": 400},
    "reference_answer": {"type": "string", "maxLength": 900},
    "key_points": {"type": "array", "items": {"type": "string"}}}}  # facts a correct answer must contain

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
    last, leaky = None, None
    for attempt in range(3):                     # small models sometimes loop on whitespace inside the JSON
        r = client.chat.completions.create(
            model=MODEL, temperature=0.4 + 0.2 * attempt, max_tokens=700,   # cap stops runaway output
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": {"name": "item", "schema": SCHEMA}})
        try:
            d = json.loads(r.choices[0].message.content)
        except json.JSONDecodeError as e:
            last = e
            continue
        if rule and NAMES_SECTION.search(d["question"]):
            leaky = d                            # told the section, the model tends to put it in the question too
            continue
        return d
    if leaky:
        return leaky                             # every try named the section: keep it, 005c rejects it until fixed
    raise last

rows = []
plan = [json.loads(l) for l in open(plan_path, encoding="utf-8")]

def work(p):
    if p["source"] != "llm":
        return {"question": p["question"], "reference_answer": p["reference_answer"], "gold": p["gold"], "key_points": []}
    try:
        d = draft(p)
        d["gold"] = [gold_of(p)]
        return d
    except Exception as e:
        print(f"{p['id']}: draft failed ({e}); left blank for you to write")
        return {"question": "", "reference_answer": "", "gold": [gold_of(p)], "key_points": []}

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
        "fact_id": p.get("fact_id") or "", "source_text": p.get("fact_text") or "", "notes": ""})

# Rows for the ~30 questions you write yourself: fill question, reference_answer, gold, key_points
for k in range(1, 31):
    rows.append({"id": f"M{k:03d}", "category": "", "status": "", "question": "", "reference_answer": "",
                 "gold": "", "key_points": "", "fact_id": "", "source_text": "", "notes": "manual"})

with open(out, "w", newline="", encoding="utf-8-sig") as fh:     # utf-8-sig opens cleanly in Excel
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {out}: {len(plan)} drafted + 30 blank manual rows. Review every row, set status, then run 005c_eval_freeze.py.")