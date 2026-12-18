"""Step 7: generate study Q&A from the fact inventory, the material the student is fine-tuned on.

python scripts/007_gen_qa.py data/interim/facts.jsonl data/interim/sections.jsonl data/interim/bns_ipc_map.jsonl data/train/raw_qa.jsonl
Add --limit 20 to time a few facts first (it prints facts per minute and an estimate for the rest),
--plan to print how many pairs of each type every fact would get without calling a model,
--facts S303-F4,S2-F17 to (re)generate only those facts.

For every fact the generator writes PAIRS question-answer pairs (default 4) in one request. The question types follow
the fact: definitions get definition questions, punished provisions get punishment and reverse-lookup questions,
illustrations get scenarios, exceptions and provisos get "when doesn't this apply" questions, the first fact of a section
also gets a section lookup, and sections with an IPC equivalent get one IPC -> BNS question. Answers are written in the
format the eval scores (006b's system prompt): 1-3 sentences citing 'Section <n>(<sub>) of the BNS'.

Every pair is checked, and the failed ones are asked for again (MAX_TRIES requests per fact in all):
  the answer must cite the fact's section; it may cite no other BNS section except ones the section text refers to;
  the question must not name a BNS section (except section lookups); prison terms and fines must be in the section text;
  the evidence must be a verbatim quote from the section; no two questions for a fact may be the same.
An IPC question that still doesn't mention the IPC on the last try, but passes everything else, is kept as a plain one.
Pairs still failing after the last try are dropped and logged; step 8 regenerates facts left with too few.

Talks to any OpenAI-compatible server: LLM_BASE, LLM_MODEL (Qwen3-32B-AWQ on both T4s on Kaggle).
  WORKERS     parallel requests (default 4: the T4s' KV cache holds about four at once)
  PAIRS       pairs per fact (default 4)
  MAX_TRIES   requests per fact, the first included (default 3)
Section text goes first in every prompt and facts are sent in order, so requests for one section reuse vLLM's prefix cache.

Writes one line per pair to the output, and one line per fact to <output>.log (kept, dropped and why), as it goes.
Rerunning the same command resumes: facts whose last log line has no error are skipped. A line cut off by a stopped
session is removed, and so are the pairs of any fact without a finished log line; those facts are generated again.
"""
import importlib.util, json, os, re, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("metrics", os.path.join(HERE, "005d_metrics.py"))
metrics = importlib.util.module_from_spec(_spec)       # the scorer's citation parser: IPC and other laws don't count
_spec.loader.exec_module(metrics)

facts_path, sections_path, map_path, out_path = sys.argv[1:5]
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
ONLY = set(sys.argv[sys.argv.index("--facts") + 1].split(",")) if "--facts" in sys.argv else None
PLAN_ONLY = "--plan" in sys.argv
PAIRS = int(os.getenv("PAIRS", "4"))
MAX_TRIES = int(os.getenv("MAX_TRIES", "3"))
WORKERS = int(os.getenv("WORKERS", "4"))
MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")

facts = [json.loads(l) for l in open(facts_path, encoding="utf-8")]
sections = {s["section"]: s for s in (json.loads(l) for l in open(sections_path, encoding="utf-8"))}
ipc = defaultdict(list)
for r in (json.loads(l) for l in open(map_path, encoding="utf-8")):
    if r["ipc_sections"] and not r["is_new"]:
        ipc[r["bns_section"]].append(r)

# ---------- Which questions each fact gets ----------
HOW = {
    "section_lookup": "Ask what Section {sec} of the BNS deals with. The answer gives its subject in one or two sentences.",
    "ipc_confusion":  "Someone still thinks in IPC numbers: ask where 'IPC Section {ipc}' is now found in the BNS, "
                      "using the words 'IPC Section {ipc}' in the question. The answer names the BNS section that "
                      "replaced it, states the rule in a sentence, and may mention the IPC section once.",
    "definition":     "Ask what the term or concept means under the BNS, or what must be proven for it. "
                      "The answer gives the definition faithfully.",
    "punishment":     "Ask what punishment the BNS prescribes for the conduct in the fact, describing that conduct in "
                      "the question rather than naming a section number. "
                      "The answer states the punishment exactly: kind of imprisonment, minimum and maximum term, fine, "
                      "death or life where given.",
    "reverse_lookup": "Describe the conduct in everyday words and ask which BNS section deals with it.",
    "scenario":       "Write a short realistic scenario with invented Indian names (not A, B or Z) and ask whether, or "
                      "which, offence is committed and under which section. If the section has illustrations, change "
                      "their facts rather than retelling them.",
    "exception":      "Ask a question whose correct answer depends on the exception, proviso or explanation being "
                      "taught, for example when the rule does not apply or what it does not cover. Name the rule it "
                      "qualifies.",
    "direct":         "Ask what the BNS says, requires or allows on this point, naming the offence, term or rule, in "
                      "plain words.",
}
STYLE = ("Write each question the way a law student, police officer or citizen would ask it: plain words, no statute "
         "wording copied, under 40 words, and each question different from the others. Every question must make sense "
         "on its own, to someone who has not seen the section: never write 'this provision', 'this section', 'the text' "
         "or 'the fact'; name the offence, term or rule instead. In each answer, cite the section once, inside a "
         "sentence ('Under Section ... of the BNS, ...' or '... is punishable under Section ... of the BNS'); no "
         "citation in brackets at the end, and no notes in square brackets. ")

first_of, seen = {}, set()                              # is this the first fact of its section?
for f in facts:
    first_of[f["id"]] = f["section"] not in seen
    seen.add(f["section"])

# Each IPC mapping row gets one question, on the first fact of its sub-section ((2) -> the first fact labelled (2)...),
# or on the section's first fact when it names no sub-section or none matches. Such a question cites the bare section:
# the row maps IPC 376 to Section 64, not to 64(1), the sub-section of the fact that happens to carry the question.
ipc_of, ipc_whole = defaultdict(list), set()
for sec, rows in ipc.items():
    fs = [f for f in facts if f["section"] == sec]
    for r in rows:
        by_sub = next((f for f in fs if r["bns_sub"] and (f.get("label") or "").startswith(r["bns_sub"])), None)
        owner = by_sub or (fs[0] if fs else None)
        if owner:
            ipc_of[owner["id"]].append(r)
            if not by_sub:
                ipc_whole.add(owner["id"])
ipc_rows_for = lambda f: ipc_of.get(f["id"], [])

def gold_of(f, kind):
    """The citation, from the fact's label: '(2)(a)' or '(2)Expl1' -> '303(2)', 'main' -> '303'. Section lookups, and
    IPC questions whose mapping row names no sub-section, cite the bare section."""
    m = re.match(r"\((\d+[A-Z]?)\)", f.get("label") or "")
    whole = kind == "section_lookup" or (kind == "ipc_confusion" and f["id"] in ipc_whole)
    return str(f["section"]) if whole or not m else f"{f['section']}({m.group(1)})"

def types_for(f):
    """Question types for a fact, most specific first, then plain questions to fill PAIRS; at most two of a type."""
    t = []
    if first_of[f["id"]]:
        t.append("section_lookup")
    if ipc_rows_for(f):
        t.append("ipc_confusion")
    tags = set(f.get("tags") or [])
    if "definition" in tags:
        t += ["definition", "definition"]
    if f.get("punishment"):
        t += ["punishment", "reverse_lookup"]
    if f["kind"] == "illustration":
        t += ["scenario", "scenario"]
    if f["kind"] in ("exception", "proviso", "explanation") or "exception" in tags:
        t += ["exception", "exception"]
    if f.get("punishment") and f["kind"] in ("provision", "clause"):
        t.append("scenario")
    t += ["direct", "reverse_lookup" if f["kind"] in ("provision", "clause") else "direct", "direct"]
    out, n = [], Counter()
    for x in t:
        if n[x] < 2:
            out.append(x)
            n[x] += 1
    return out[:PAIRS]

if PLAN_ONLY:
    c = Counter(x for f in facts for x in types_for(f))
    print(f"{len(facts)} facts, {sum(c.values())} pairs planned:", dict(c.most_common()))
    sys.exit()

# ---------- Checks ----------
NAMES_BNS_SECTION = lambda q: bool(metrics.cited(q))      # "Section 303" counts, "Section 379 of the IPC" doesn't
SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                    "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALE = {"hundred": 100, "thousand": 1000, "lakh": 10**5, "lakhs": 10**5, "crore": 10**7, "crores": 10**7}
W = rf"\b(?:{'|'.join([*SMALL, *TENS, *SCALE])})\b"
AFTER_SCALE = "".join(f"(?<={s})" if i == 0 else f"|(?<={s})" for i, s in enumerate(SCALE))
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
    out = {}
    for m in AMOUNT.finditer(text or ""):
        n, unit = (m["cur"], "rupee") if m["cur"] else (m["num"], m["unit"].lower().rstrip("s"))
        out.setdefault((value(n), unit), m.group(0).strip())
    return out

DEPENDS = re.compile(r"\b(?:this|the above|the said|the given|that) (?:provision|section|sub-section|clause|text|fact|"
                     r"explanation|exception|proviso|illustration)\b", re.I)
TAIL_CITE = re.compile(r"\((?:see |as per |under )?sections? [^()]*(?:\([^()]*\)[^()]*)*\)\.?\s*$", re.I)    # "... scope. (Section 1 of the BNS)"
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[‘’“”\"']", "'", t or "")).strip().lower()   # every quote mark alike
_law = {}
def law(sec):
    """What a section's text allows an answer to contain: its amounts, the sections it refers to, its normalised text."""
    if sec not in _law:
        text = sections[sec]["text"]
        _law[sec] = (amounts(text), {int(b) for b in metrics.bases(metrics.cited(text))} | {sec}, words(text))
    return _law[sec]

def cites(answer, gold):
    a = re.sub(r"\s+\(", "(", answer)
    return re.search(rf"\bsections?\s*{re.escape(gold)}(?!\d)", a, re.I) is not None

def words(t):
    """Lowercase words in order, without punctuation, dashes or labels such as (1), (a) or (iv) anywhere: the Act
    writes "committed by -\n(a) any citizen", a model quoting it writes "committed by any citizen"."""
    return re.findall(r"[a-z0-9]+", re.sub(r"\(\w{1,4}\)", " ", (t or "").lower()))

def quoted(ev, text):
    """Is ev a quote from text (the section's words())? Quote marks, punctuation and labels don't matter. It may skip
    words with "...": then each piece must be at least three words long and come after the piece before it. A piece of
    ten words or more may differ in up to a tenth of its words, if the rest is one unbroken run of the Act's words."""
    pieces = [w for w in (words(x) for x in re.split(r"\.\.\.|…", ev)) if w]   # "..." at either end leaves an empty piece
    if not pieces or (len(pieces) > 1 and any(len(w) < 3 for w in pieces)):
        return False
    at = 0
    for w in pieces:
        m = SequenceMatcher(None, text, w, autojunk=False).find_longest_match(at, len(text), 0, len(w))
        if m.size < (len(w) - len(w) // 10 if len(w) >= 10 else len(w)):
            return False
        at = m.a + m.size
    return True

def problems(p, f, kind, asked):
    q, a, ev = p.get("question", "").strip(), p.get("answer", "").strip(), p.get("evidence", "").strip()
    amt, allowed, text = law(f["section"])
    out = []
    if kind != "section_lookup" and NAMES_BNS_SECTION(q):
        out.append("question names a BNS section")
    if not cites(a, gold_of(f, kind)):
        out.append(f"answer does not cite Section {gold_of(f, kind)}")
    other = sorted({int(b) for b in metrics.bases(metrics.cited(a))} - allowed)
    if other:
        out.append(f"answer cites other sections {other}")
    if len(q) > 300 or len(q) < 15:
        out.append("question length")
    if len(a) < 60:                                    # "This is covered under Section 1(3) of the BNS." teaches no rule
        out.append("answer too short")
    # An answer may repeat a scenario's invented facts ("Ravi, 25 years old, took Rs. 40,000"); a punishment answer's
    # terms must all come from the section, whatever its question says.
    given = {} if kind == "punishment" else amounts(q)
    for key, x in amounts(a).items():
        if key not in amt and key not in given:
            out.append(f"'{x}' is not in the section text")
    if DEPENDS.search(q):
        out.append("question depends on the section text")
    if "[" in a or TAIL_CITE.search(a):
        out.append("answer has a bracketed citation or note")
    if re.search(r"\bevidence\W{0,3}:|\*\*", a, re.I):   # the label "**Evidence**: '...'"; S.2 defines "evidence" itself
        out.append("answer quotes its evidence")
    if kind == "ipc_confusion" and not re.search(r"\bIPC\b|Indian Penal Code", q, re.I):
        out.append("IPC question does not mention the IPC")
    if kind == "section_lookup" and f["section"] not in {int(b) for b in metrics.bases(metrics.cited(q))}:
        out.append("section lookup does not name its section")
    if len(norm(ev)) < 8 or not quoted(ev, text):      # short clauses ("(c) a vessel;") quote short
        out.append(f"evidence is not a quote from the section [{' '.join(ev[:100].split())}]")
    if norm(q) in asked:
        out.append("repeats another question")
    return out

# ---------- Generation ----------
from openai import OpenAI
client = OpenAI(base_url=os.getenv("LLM_BASE", "http://localhost:11434/v1"), api_key="none", max_retries=4)
SYSTEM = ("You write study questions and model answers about the Bharatiya Nyaya Sanhita, 2023 (BNS), India's criminal "
          "code, which replaced the Indian Penal Code on 1 July 2024. Answers are correct only according to the section "
          "text given, 1-3 sentences, in your own words, and cite the section exactly as told.")

def section_text(f):
    """The section, or for very long ones (S.2 is 12,700 characters) a 6,000-character window around the fact."""
    t = sections[f["section"]]["text"]
    if len(t) <= 6000:
        return t
    i = max(0, norm(t).find(norm(f["text"])[:80]))      # position in normalised text is close enough for a window
    lo = max(0, min(i - 2500, len(t) - 6000))
    return ("..." if lo else "") + t[lo:lo + 6000] + ("..." if lo + 6000 < len(t) else "")

def ask(f, kinds):
    sec = sections[f["section"]]
    tasks = []
    for k, kind in enumerate(kinds, 1):
        cite = f"Section {gold_of(f, kind)} of the BNS"
        how = HOW[kind].format(sec=f["section"], ipc=", ".join(sorted({s for r in ipc_rows_for(f) for s in r["ipc_sections"]})))
        rule = "" if kind == "section_lookup" else " The question must not mention any BNS section number."
        tasks.append(f"{k}. ({kind}) {how}{rule} The answer cites '{cite}'.")
    prompt = (f"Section {sec['section']}: {sec['title']}\nSection text:\n{section_text(f)}\n\n"     # same for every fact of a section
              f"Fact to teach (label {f['label']}):\n{f['text']}\n"
              + (f"Lead-in for this clause: {f['context']}\n" if f.get("context") else "")
              + f"\nWrite {len(kinds)} question-answer pairs about this fact, one per task, in this order:\n"
              + "\n".join(tasks)
              + f"\n\n{STYLE}Each answer cites only the section it is told to, plus any section the text itself refers to. "
                "'evidence' is a short verbatim quote (10-40 words) from the section text that supports the answer. "
                "Every answer states the rule itself in a full sentence, not only where it is found. "
                "Keep the quote out of the answer: the answer is what a student would say, with no 'Evidence:' label, "
                "no quote of the section and no bold text.")
    schema = {"type": "object", "required": ["pairs"], "properties": {"pairs": {
        "type": "array", "minItems": len(kinds), "maxItems": len(kinds),
        "items": {"type": "object", "required": ["question", "answer", "evidence"], "properties": {
            "question": {"type": "string", "maxLength": 400},
            "answer": {"type": "string", "maxLength": 900},
            "evidence": {"type": "string", "maxLength": 400}}}}}}
    r = client.chat.completions.create(
        model=MODEL, temperature=0.7, max_tokens=320 * len(kinds) + 100,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": "pairs", "schema": schema}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    usage = r.usage.completion_tokens if r.usage else 0
    content = re.sub(r"(?s)<think>.*?</think>", "", r.choices[0].message.content or "")
    pairs = json.loads(content)["pairs"]
    return pairs[:len(kinds)], usage

def generate(f):
    need, kept, last_issues, tokens, err = types_for(f), [], {}, 0, None
    asked = set()
    for attempt in range(MAX_TRIES):
        if not need:
            break
        try:
            pairs, used = ask(f, need)
            tokens += used
        except Exception as e:                   # bad JSON, a cut-off reply or a server error: try again
            err = f"{type(e).__name__}: {e}"[:150]
            continue
        still = []
        for kind, p in zip(need, pairs + [{}] * (len(need) - len(pairs))):
            issues = problems(p, f, kind, asked)
            as_kind = kind
            if issues == ["IPC question does not mention the IPC"] and attempt == MAX_TRIES - 1:
                issues, as_kind = [], "direct"   # a good question that ignores the IPC: keep it as a plain one
            if issues:
                still.append(kind)
                last_issues[kind] = issues
            else:
                asked.add(norm(p["question"]))
                kept.append({"kind": as_kind, "gold": gold_of(f, kind),     # the citation it was checked against
                             **{k: p[k].strip() for k in ("question", "answer", "evidence")}})
                last_issues.pop(kind, None)
        need = still
    rows = [{"id": f"{f['id']}-Q{k}", "fact_id": f["id"], "section": f["section"], "type": p["kind"],
             "question": p["question"], "answer": p["answer"], "evidence": p["evidence"],
             "gold": p["gold"], "model": MODEL} for k, p in enumerate(kept, 1)]
    log = {"fact_id": f["id"], "kept": len(rows), "dropped": need, "issues": {k: last_issues.get(k) for k in need},
           "tokens": tokens}
    if err and not rows:
        log["error"] = err
    return rows, log

# ---------- Resume, run, report ----------
log_path = out_path + ".log"

def parse(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError:                 # blank, or mangled when a session stopped mid-write
        return None

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [r for r in map(parse, fh) if r]

for p in (out_path, log_path):                   # a session stopped mid-write leaves a last line with no newline:
    if os.path.exists(p):                        # cut it off, or the next line written would be glued onto it
        with open(p, "rb+") as fh:
            data = fh.read()
            if data and not data.endswith(b"\n"):
                fh.truncate(data.rfind(b"\n") + 1)

last = {r["fact_id"]: r for r in read_jsonl(log_path)}       # a fact's latest line counts: --facts may have redone it
done = {k for k, r in last.items() if not r.get("error")}
if ONLY:
    done -= ONLY                                 # regenerating chosen facts
# A fact's pairs are written just before its log line, so the pairs of a fact that isn't done are its old pairs
# (--facts) or were left by a session stopped between the two writes. Drop them: the fact is generated again.
if os.path.exists(out_path):
    with open(out_path, encoding="utf-8") as fh:
        lines = [l for l in fh if l.strip()]
    keep = [l for l in lines if (r := parse(l)) and r["fact_id"] in done]
    if len(keep) < len(lines):
        with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
            fh.writelines(keep)
        os.replace(out_path + ".tmp", out_path)  # a stop mid-rewrite leaves the old file whole
        print(f"Removed {len(lines) - len(keep)} pairs of facts that are generated again")
todo = [f for f in facts if f["id"] not in done and (ONLY is None or f["id"] in ONLY)]
if LIMIT:
    todo = todo[:LIMIT]
print(f"{len(todo)} facts to generate ({len(done)} already in {log_path}); model {MODEL}, "
      f"{PAIRS} pairs per fact, {WORKERS} at a time")

os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
lock, n, kept_total, tokens_total, t0 = threading.Lock(), 0, 0, 0, time.time()
out_fh, log_fh = open(out_path, "a", encoding="utf-8"), open(log_path, "a", encoding="utf-8")

def run(f):
    global n, kept_total, tokens_total
    rows, log = generate(f)
    with lock:
        for r in rows:
            out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log_fh.write(json.dumps(log, ensure_ascii=False) + "\n")
        out_fh.flush(); log_fh.flush()
        n += 1; kept_total += len(rows); tokens_total += log["tokens"]
        mins = (time.time() - t0) / 60
        rate = n / mins if mins else 0
        print(f"\r{n}/{len(todo)} facts, {kept_total} pairs, {rate:.1f} facts/min, {tokens_total / max(mins * 60, 1):.0f} tok/s"
              + (f", ~{(len(todo) - n) / rate:.0f} min left" if rate else ""), end="", flush=True)

with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    list(ex.map(run, todo))
out_fh.close(); log_fh.close()
print()

last = {r["fact_id"]: r for r in read_jsonl(log_path)}
GENERIC = [(r"^'.*'(?= is not in the section text)", "an amount"), (r"Section \d\S*", "its section"), (r" \[.*\]$", "")]
def reason(issue):
    """An issue without its specifics, so issues can be counted: "'Rs. 500' is not in..." -> "an amount is not in..."."""
    for pat, rep in GENERIC:
        issue = re.sub(pat, rep, issue)
    return issue
dropped = Counter(k for r in last.values() for k in r["dropped"])
why = Counter(reason(i) for r in last.values() for v in r["issues"].values() if v for i in v)
short = [k for k, r in last.items() if len(r["dropped"]) > 1 and not r.get("error")]   # facts are planned 3 or 4 pairs
failed = [k for k, r in last.items() if r.get("error")]
print(f"{sum(r['kept'] for r in last.values())} pairs for {len(last)} facts in {out_path}")
if dropped:
    print(f"Dropped after {MAX_TRIES} tries: {dict(dropped.most_common())}; why: {dict(why.most_common(6))}")
if short:
    print(f"{len(short)} facts lost more than one of their planned pairs (step 8 regenerates them): {short[:10]}")
if failed:
    print(f"{len(failed)} facts got no reply at all and will be tried again on the next run: {failed[:10]}")
if LIMIT and n:
    mins = (time.time() - t0) / 60
    print(f"Timing: {n} facts in {mins:.1f} min; all {len(facts)} facts would take about {len(facts) / n * mins / 60:.1f} h "
          f"at this rate.")
