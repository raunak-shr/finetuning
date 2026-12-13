"""Step 5c: turn the reviewed sheet into the frozen eval set.

python scripts/005c_eval_freeze.py data/eval/v3/review_v3.csv data/eval/v3/eval.jsonl
Keeps rows with status keep or edit, checks them, writes eval.jsonl and its SHA-256 to eval.sha256.
Run it once. After the baselines (step 6) the file must never change: check with --verify.
"""
import csv, hashlib, json, re, sys

CATS = {"section_lookup", "reverse_lookup", "punishment", "definition", "scenario",
        "exception", "ipc_confusion", "unanswerable"}

if sys.argv[1] == "--verify":
    path = sys.argv[2]
    want = open(path.replace(".jsonl", ".sha256")).read().split()[0]
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    sys.exit(print("eval set unchanged" if got == want else "EVAL SET CHANGED: results are not comparable") or (got != want))

src, out = sys.argv[1], sys.argv[2]
items, problems = [], []
with open(src, encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        status = r["status"].strip().lower()
        if status not in ("keep", "edit"):
            continue
        rid, cat = r["id"], r["category"].strip()
        gold = []                                    # accept "303(2)", "Section 303(2)", "S. 303", comma or ; separated
        for g in re.split(r"[;,]", r["gold"]):
            g = re.sub(r"(?i)^\s*(section|sec\.?|s\.)\s*", "", g.strip()).replace(" ", "")
            if g and g not in gold:
                gold.append(g)
        if cat not in CATS:
            problems.append(f"{rid}: category '{cat}' is not one of {sorted(CATS)}")
        if not r["question"].strip() or not r["reference_answer"].strip():
            problems.append(f"{rid}: question or reference answer is empty")
        if cat == "unanswerable" and gold:
            problems.append(f"{rid}: unanswerable items must have no gold section")
        if cat != "unanswerable" and not gold:
            problems.append(f"{rid}: needs at least one gold section, e.g. 303(2)")
        for g in gold:
            if not re.fullmatch(r"\d{1,3}(\([0-9A-Za-z]+\))*", g) or not 1 <= int(re.match(r"\d+", g).group()) <= 358:
                problems.append(f"{rid}: gold '{g}' is not a BNS section like 303 or 303(2)")
        # only section lookups ask about a section by number; IPC-confusion and unanswerable questions name an
        # IPC or nonexistent section on purpose. Anywhere else the number gives the answer away.
        if cat not in ("section_lookup", "ipc_confusion", "unanswerable") and re.search(r"\bsection\s*\d", r["question"], re.I):
            problems.append(f"{rid}: {cat} question gives away a section number")
        items.append({"id": rid, "category": cat, "question": r["question"].strip(),
                      "reference_answer": r["reference_answer"].strip(), "gold": gold,
                      "key_points": [k.strip() for k in r["key_points"].split(";") if k.strip()],
                      "fact_id": r["fact_id"] or None, "origin": "manual" if rid.startswith("M") else "drafted"})

qs = [i["question"].lower() for i in items]
problems += [f"duplicate question: {q[:60]}" for q in {q for q in qs if qs.count(q) > 1}]
if problems:
    print("Fix these in the sheet, then run again:\n  " + "\n  ".join(problems))
    sys.exit(1)

with open(out, "w", encoding="utf-8", newline="\n") as fh:
    for i in items:
        fh.write(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n")
digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
open(out.replace(".jsonl", ".sha256"), "w").write(f"{digest}  {out}\n")

counts = {}
for i in items:
    counts[i["category"]] = counts.get(i["category"], 0) + 1
print(f"Frozen {len(items)} items -> {out}\nSHA-256 {digest}\nby category: {counts}")