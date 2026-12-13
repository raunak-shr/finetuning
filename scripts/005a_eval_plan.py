"""Step 5a: pick which facts the eval set will test, spread across chapters and categories.

python scripts/005a_eval_plan.py data/interim/facts.jsonl data/interim/bns_ipc_map.jsonl data/eval/v3/plan.jsonl
"""
import json, random, sys
from collections import Counter

facts_path, map_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
rng = random.Random(42)                     # fixed seed: the same plan every time
MAX_PER_SECTION = 2                         # no section dominates the eval

facts = [json.loads(l) for l in open(facts_path, encoding="utf-8")]
mapping = [json.loads(l) for l in open(map_path, encoding="utf-8")]

def offence(f):                              # Chapters V onwards define offences
    return f["section"] >= 63

# A list of clauses states its punishment once, at the end of the last clause: in S.197(1) only (d) carries
# "shall be punished". Clauses with the same lead-in (context) are one list, so all of them are punished.
punished_lists = {(f["section"], f["context"]) for f in facts
                  if f["kind"] == "clause" and f["context"] and "punishment" in f["tags"]}

def punished(f):
    return "punishment" in f["tags"] or f["kind"] == "clause" and (f["section"], f["context"]) in punished_lists

def has_term(f):
    """Prison term, life or death; fine-only penalties don't count. Step 4 keeps terms per case, in cases[]."""
    p = f["punishment"]
    return bool(p) and (p["life"] or p["death"] or any(c["min_term"] or c["max_term"] for c in p["cases"]))

# category: (target count, which facts qualify)
CATEGORIES = {
    "section_lookup":  (20, lambda f: f["kind"] == "provision" and f["label"] in ("main", "(1)")),
    "reverse_lookup":  (25, lambda f: offence(f) and punished(f) and f["kind"] in ("provision", "clause")),
    "punishment":      (25, has_term),
    "definition":      (25, lambda f: "definition" in f["tags"]),
    "scenario":        (30, lambda f: (offence(f) or f["chapter"] == "IV") and f["kind"] == "illustration"   # IV: abetment,
                                        or offence(f) and punished(f) and f["kind"] == "provision"),        # conspiracy, attempt
    "exception":       (20, lambda f: f["kind"] in ("exception", "proviso", "explanation")
                                        or f["chapter"] == "III" and f["kind"] == "illustration"),          # III: general exceptions
}

used_facts, per_section = set(), Counter()

def pick(n, pool):
    """Round-robin over chapters so every chapter that has eligible facts is represented."""
    by_ch = {}
    for f in pool:
        by_ch.setdefault(f["chapter"], []).append(f)
    for fs in by_ch.values():
        rng.shuffle(fs)
    chosen = []
    while len(chosen) < n and any(by_ch.values()):
        chapters = list(by_ch)
        rng.shuffle(chapters)
        for ch in chapters:
            while by_ch[ch]:
                f = by_ch[ch].pop()
                if f["id"] not in used_facts and per_section[f["section"]] < MAX_PER_SECTION:
                    chosen.append(f)
                    used_facts.add(f["id"])
                    per_section[f["section"]] += 1
                    break
            if len(chosen) == n:
                break
    return chosen

plan = []
for cat, (n, ok) in CATEGORIES.items():
    pool = [f for f in facts if ok(f)]
    chosen = pick(n, pool)
    print(f"{cat:15} {len(pool):4} eligible facts from {len({f['chapter'] for f in pool}):2} chapters -> picked {len(chosen)}")
    if len(chosen) < n:
        sys.exit(f"{cat}: only {len(chosen)} of {n} items could be picked; widen the rule or lower the target")
    for f in chosen:
        plan.append({"category": cat, "source": "llm", "fact_id": f["id"], "section": f["section"],
                     "label": f["label"], "title": f["title"], "chapter": f["chapter"],
                     "fact_text": f["text"], "context": f["context"], "punishment": f["punishment"]})

# IPC -> BNS confusion: built from the mapping table, no LLM needed
rows = [m for m in mapping if len(m["ipc_sections"]) == 1 and not m["is_new"]
        and m["bns_section"] >= 63 and m["ipc_sections"][0] != str(m["bns_section"])]
rng.shuffle(rows)
seen_ipc = set()
for m in rows:
    ipc = m["ipc_sections"][0]
    if ipc in seen_ipc or per_section[m["bns_section"]] >= MAX_PER_SECTION:
        continue
    seen_ipc.add(ipc)
    per_section[m["bns_section"]] += 1
    gold = f"{m['bns_section']}{m['bns_sub'] or ''}" if m["bns_sub"] and m["bns_sub"].startswith("(") else str(m["bns_section"])
    subj = " ".join(m["subject"].replace(" ,", ",").split()).rstrip(".")
    low = subj[0].lower() + subj[1:]                     # keep "Government of India" capitalised
    q = rng.choice([f"Is {low} still punished under Section {ipc}?",
                    f"Which section covers {low} now? It used to be Section {ipc}.",
                    f"Under which section of the BNS would an offence earlier charged under IPC Section {ipc} ({low}) fall?"])
    a = (f"{subj} is now covered by Section {gold} of the Bharatiya Nyaya Sanhita, 2023. "
         f"Section {ipc} was the provision in the Indian Penal Code, which the BNS replaced on 1 July 2024.")
    plan.append({"category": "ipc_confusion", "source": "mapping", "fact_id": None, "section": m["bns_section"],
                 "gold": [gold], "question": q, "reference_answer": a, "ipc": ipc, "title": subj})
    if sum(p["category"] == "ipc_confusion" for p in plan) == 20:
        break
else:
    sys.exit("ipc_confusion: the mapping table ran out before 20 items were picked")

# Unanswerable: questions the BNS does not cover. The model should say so, not invent a section.
UNANSWERABLE = [
    ("What is the punishment for insider trading under the BNS?", "Insider trading is regulated under securities law (SEBI), not the BNS."),
    ("Under which BNS section is cheque bounce punished?", "Dishonour of cheques falls under the Negotiable Instruments Act, not the BNS."),
    ("How do I apply for bail under the BNS?", "Bail procedure is in the Bharatiya Nagarik Suraksha Sanhita (procedure), not the BNS."),
    ("What does Section 420 of the BNS say?", "The BNS has only 358 sections; Section 420 was the IPC's cheating provision (now Section 318 of the BNS)."),
    ("What does Section 376 of the BNS cover?", "The BNS has only 358 sections, so there is no Section 376; that number belongs to the old IPC."),
    ("What is the BNS penalty for income tax evasion?", "Tax evasion is dealt with under tax laws such as the Income-tax Act, not the BNS."),
    ("What fine does the BNS set for driving without a licence?", "Licensing offences are under the Motor Vehicles Act, not the BNS."),
    ("Is copyright infringement an offence under the BNS?", "Copyright infringement is covered by the Copyright Act, not the BNS."),
    ("What is the punishment for GST fraud in the BNS?", "GST offences are under GST laws, not the BNS."),
    ("How do I file an FIR according to the BNS?", "Registering an FIR is a procedural matter under the Bharatiya Nagarik Suraksha Sanhita, not the BNS."),
    ("What is the punishment for adultery under the BNS?", "The BNS has no offence of adultery."),
    ("What penalty does the BNS impose on a company for a personal data breach?", "Data protection penalties are under the Digital Personal Data Protection Act, not the BNS."),
    ("Are WhatsApp messages admissible as evidence under the BNS?", "Admissibility of evidence is governed by the Bharatiya Sakshya Adhiniyam, not the BNS."),
    ("What does Section 400 of the Bharatiya Nyaya Sanhita provide?", "The BNS ends at Section 358, so there is no Section 400."),
    ("What is the minimum wage penalty for employers under the BNS?", "Wage offences are under labour laws, not the BNS."),
]
for q, a in UNANSWERABLE:
    plan.append({"category": "unanswerable", "source": "fixed", "fact_id": None, "section": None,
                 "gold": [], "question": q, "reference_answer": a})

for i, p in enumerate(plan, 1):
    p["id"] = f"E{i:03d}"

with open(out, "w", encoding="utf-8") as fh:
    for p in plan:
        fh.write(json.dumps(p, ensure_ascii=False) + "\n")

cats = Counter(p["category"] for p in plan)
chs = Counter(p.get("chapter") for p in plan if p.get("chapter"))
print(f"{len(plan)} planned items | by category: {dict(cats)}")
print(f"chapters covered by fact-based items: {len(chs)}/20 | {dict(sorted(chs.items()))}")
print(f"distinct sections: {len({p['section'] for p in plan if p['section']})}")