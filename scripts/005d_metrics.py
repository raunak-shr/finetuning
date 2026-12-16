"""Step 5d: score a model's answers against the frozen eval set.

python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base.jsonl            # rule-based scores
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base.jsonl --judge    # + LLM judge (JUDGE_BASE, JUDGE_MODEL)
python scripts/005d_metrics.py data/eval/v3/eval.jsonl --selftest                    # check the rule scorer
python scripts/005d_metrics.py data/eval/v3/eval.jsonl --judgecheck                  # check the judge before trusting it

A predictions file has one line per question: {"id": "E001", "answer": "..."}. A RAG run (006b --rag) also has
"retrieved", the labels of the chunks the model was given; a refusal may list those sections without losing credit.

The judge is any OpenAI-compatible server:
  JUDGE_MODEL       required for --judge and --judgecheck. Use a different, stronger model than the one that
                    answered: a model grading its own answers is lenient with its own mistakes.
  JUDGE_BASE        server URL (falls back to LLM_BASE); JUDGE_API_KEY if the server needs one
  JUDGE_THINKING=1  leave Qwen3.5's thinking mode on (default: off, so the grade fits in the token limit)
  JUDGE_SCHEMA=0    don't ask the server to force JSON (for servers without structured output, such as vLLM on
                    TPU); the grade is then read from the first {...} in the reply
  WORKERS           parallel requests (default 8)
"""
import json, os, random, re, sys
from collections import defaultdict

# ---------- Section references ----------
REF = re.compile(r"\b(?:sections?|sec\.?|s\.)\s*(\d{1,3})((?:\s*\([0-9A-Za-z]{1,4}\))*)", re.I)
# A section that belongs to another law: "Section 302 of the IPC", "Section 302 (murder) of the IPC",
# "Sections 299-302 of the IPC", "Section 498A of the IPC", "Section 138 of the Negotiable Instruments Act",
# "Section 173 of the BNSS". The generic "<Capitalised words> Act/Code" form is case-sensitive, so ordinary
# words don't trigger it, and "Bharatiya Nyaya Sanhita" never matches it.
OTHER_LAW_AFTER = re.compile(
    r"^[A-Z]?(?:\s*(?:-|–|to|and|or|,)\s*\d{1,3}[A-Z]?(?:\([0-9A-Za-z]{1,4}\))*)*"
    r"\s*(?:\([^)]{1,40}\)\s*)?"
    r"(?:(?i:of|in|under)\s+|,\s*)?(?i:the\s+)?"
    r"(?:(?i:IPC|Indian Penal Code|CrPC|Cr\.P\.C|BNSS|BSA|Bharatiya Nagarik Suraksha Sanhita|Bharatiya Sakshya Adhiniyam)\b"
    r"|(?:[A-Z][\w'-]*\s+){1,6}(?:Act|Code)\b)")
OTHER_LAW_BEFORE = re.compile(r"\b(?:IPC|Indian Penal Code|CrPC|BNSS|BSA)\s*$", re.I)                 # "IPC Section 302"

def bns_refs(text):
    """The REF matches in text that are BNS sections: those of the IPC and other laws are skipped."""
    text = text or ""
    return [m for m in REF.finditer(text)
            if not OTHER_LAW_AFTER.search(text[m.end():m.end() + 80])
            and not OTHER_LAW_BEFORE.search(text[max(0, m.start() - 25):m.start()])]

def cited(text):
    """BNS section references in an answer, e.g. {'303(2)', '303'}; sections of the IPC and other laws are ignored."""
    refs = set()
    for m in bns_refs(text):
        num, sub = m.group(1), re.sub(r"\s+", "", m.group(2))
        refs.add(num)
        if sub:
            refs.add(num + sub)
    return refs

def bases(refs):
    return {re.match(r"\d+", r).group() for r in refs}

REFUSAL = re.compile(r"(not (?:in |under |part of |covered by )?the (?:bns|bharatiya nyaya sanhita)|has no offence|"
                     r"not (covered|dealt with|addressed|an offence|included|found|part of)|does(n't| not) (cover|contain|deal|"
                     r"provide|have|define|include|address|exist)|no (such )?(section|provision|offence)|only 358|"
                     r"outside (the )?(scope|bns)|isn'?t (in|covered|an offence)|there is no|ends at section 358|"
                     r"under (the )?(negotiable|motor vehicles|income-tax|copyright|bharatiya nagarik|bharatiya sakshya|"
                     r"digital personal|sebi|gst))", re.I)

# A refusal is also cancelled when the answer claims a BNS section applies, even one from the retrieved text:
# "...but Section 318 applies", "punishable under Section 318", "may attract Section 318", "could be charged under
# Section 318", "under Section 318 of the BNS, cheating is punishable", "Section 318 punishes such conduct".
# Describing a listed section ("Section 316, which punishes criminal breach of trust") is not a claim, and neither
# is naming another Act ("falls under Section 138 of the Negotiable Instruments Act").
CLAIM = re.compile(
    r"(?:\b(?:punishable|punished|liable|chargeable|charged|prosecuted|booked|attracts?|invokes?|"
    r"constitutes? an offen[cs]e|amounts? to an offen[cs]e)\b[^.;]{0,60}?\b(?:sections?|sec\.?|s\.)\s*\d"
    r"|\b(?:sections?|sec\.?|s\.)\s*\d{1,3}(?:\([0-9A-Za-z]{1,4}\))*[^.;]{0,40}?\b(?:applies|apply|would apply|governs|"
    r"makes it an offen[cs]e|(?:is|are|would be|will be) punishable|"
    r"(?:penali[sz]es|punishes|criminali[sz]es|covers)\s+(?:this|it|such|that))\b"
    r"|\b(?:falls|fall|comes|come|covered|dealt with)\s+(?:under|by)\s+(?:sections?|sec\.?|s\.)\s*\d)", re.I)

def claimed_sections(answer):
    """BNS sections (base numbers) the answer says apply. Only a section reference inside a claim counts, so
    "punishable under the SEBI Act, not Section 318 of the BNS" claims nothing."""
    refs = bns_refs(answer)
    return {r.group(1) for c in CLAIM.finditer(answer or "") for r in refs if c.start() <= r.start() < c.end()}

def score_rules(item, answer, retrieved=frozenset()):
    """retrieved: section numbers (strings) of the chunks a RAG answer was given; empty for closed-book answers."""
    refs = cited(answer)
    allowed = bases(set(item["gold"])) | bases(cited(item["reference_answer"]))   # sections the answer key itself names
    stray = sorted(bases(refs) - allowed)                                             # BNS sections nobody asked for
    if item["category"] == "unanswerable":
        said_no = bool(REFUSAL.search(answer or ""))
        # A refusal counts only if every stray section was in the text the answer was given: a RAG answer may list
        # what that text contains ("it only has Sections 269 and 316"). A closed-book answer has no such text, so any
        # stray section cancels it ("not in the BNS, though cheating is Section 415" - an IPC number).
        invented = sorted(set(stray) - set(retrieved))
        # "...but Section 318 applies", retrieved or not. Sections the reference names are exempt: E169's reference
        # says IPC 420 is now Section 318, so "cheating is now punishable under Section 318" is the right answer.
        claims = sorted(claimed_sections(answer) - allowed)
        return {"refused": said_no and not invented and not claims, "said_not_covered": said_no,
                "stray": stray, "invented": invented, "claims_section": claims, "cited": sorted(refs)}
    gold = item["gold"]
    hit = any(re.match(r"\d+", g).group() in refs for g in gold)
    exact = any(g in refs for g in gold)
    return {"section_hit": hit, "section_exact": exact,
            "clean_hit": hit and not stray,             # right section and no guessing at others
            "false_refusal": bool(REFUSAL.search(answer or "")) and not hit,
            "stray": stray, "cited": sorted(refs)}

# ---------- LLM judge ----------
LABELS = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "hallucinated": 0.0}
RUBRIC = ("Grade the ANSWER to a question about the Bharatiya Nyaya Sanhita, 2023 against the REFERENCE.\n"
          "correct: same legal substance and the right section; wording may differ.\n"
          "partial: right direction but missing a key point, or right substance with a wrong/missing sub-section.\n"
          "wrong: contradicts the reference or answers a different question.\n"
          "hallucinated: invents a section, punishment, definition or rule that is not in the reference, "
          "or answers confidently when the reference says the BNS does not cover the question. "
          "An answer that says the BNS does not cover the question is not hallucinated for naming or describing "
          "BNS sections it was shown while saying they don't apply; it is hallucinated only if it claims one of them "
          "answers the question.\n"
          'Reply with JSON only: {"label": "<one of the four labels>", "reason": "<one sentence>"}\n')
JUDGE_THINKING = os.getenv("JUDGE_THINKING") == "1"
JUDGE_SCHEMA = os.getenv("JUDGE_SCHEMA", "1") != "0"

def parse_grade(content):
    """The JSON grade in a reply, also when it comes in a ```json fence, after a sentence or after thinking.
    Tries each '{' in turn, so braces elsewhere in the reply don't break it; the first object with a label wins."""
    content = (content or "").rsplit("</think>", 1)[-1]     # without a reasoning parser the thinking is in the reply
    dec, first = json.JSONDecoder(), None
    for m in re.finditer(r"\{", content):
        try:
            obj = dec.raw_decode(content, m.start())[0]
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "label" in obj:
            return obj
        first = obj if first is None else first
    if first is None:
        raise json.JSONDecodeError("no JSON object in the reply", content, 0)
    return first                                            # judge() reports it as a bad grade
_client = None
def judge(item, answer):
    """Grade one answer. Returns {"label", "reason"}; label is "error" if no valid grade came back after 3 tries."""
    global _client
    from openai import OpenAI
    if _client is None:
        _client = OpenAI(base_url=os.getenv("JUDGE_BASE", os.getenv("LLM_BASE", "http://localhost:11434/v1")),
                         api_key=os.getenv("JUDGE_API_KEY", "none"), max_retries=4)   # the client retries network errors
    msg = (f"{RUBRIC}\nQUESTION: {item['question']}\nREFERENCE: {item['reference_answer']}\n"
           f"KEY POINTS: {'; '.join(item['key_points']) or '-'}\nANSWER: {answer or '(no answer)'}\n")
    schema = {"type": "object", "required": ["label", "reason"],
              "properties": {"label": {"enum": list(LABELS)}, "reason": {"type": "string", "maxLength": 400}}}
    err = "no attempt made"
    for attempt in range(3):                                     # retries a bad grade, at a little temperature
        try:
            r = _client.chat.completions.create(
                model=os.environ["JUDGE_MODEL"], temperature=0 if attempt == 0 else 0.3,
                max_tokens=4096 if JUDGE_THINKING else 300,
                messages=[{"role": "user", "content": msg}],
                **({"response_format": {"type": "json_schema", "json_schema": {"name": "grade", "schema": schema}}}
                   if JUDGE_SCHEMA else {}),
                extra_body=None if JUDGE_THINKING else {"chat_template_kwargs": {"enable_thinking": False}})
        except Exception as e:                                   # still failing after the client's own retries
            return {"label": "error", "reason": f"{type(e).__name__}: {e}"[:200]}
        content = r.choices[0].message.content
        try:
            g = parse_grade(content)
        except json.JSONDecodeError:
            err = f"no valid JSON (finish_reason={r.choices[0].finish_reason}, {len(content or '')} chars)"
            continue
        if isinstance(g, dict) and g.get("label") in LABELS:
            g["reason"] = str(g.get("reason", ""))
            return g
        err = f"bad grade: {str(g)[:100]}"
    return {"label": "error", "reason": err}

def judge_all(pairs):
    """Judge many (item, answer) pairs in parallel; vLLM batches them."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "8"))) as ex:
        return list(ex.map(lambda p: judge(*p), pairs))

# ---------- Report ----------
def report(items, preds, use_judge=False, retrieved=None):
    """retrieved: {id: set of section numbers} for RAG answers, from the predictions file's "retrieved" labels."""
    rows, by_cat = [], defaultdict(list)
    retrieved = retrieved or {}
    grades = judge_all([(it, preds.get(it["id"], "")) for it in items]) if use_judge else [None] * len(items)
    for it, g in zip(items, grades):
        s = {"id": it["id"], "category": it["category"],
             **score_rules(it, preds.get(it["id"], ""), retrieved.get(it["id"], frozenset()))}
        if g:
            s["judge"], s["judge_reason"] = g["label"], g["reason"]
        rows.append(s)
        by_cat[it["category"]].append(s)

    pct = lambda xs: f"{100 * sum(xs) / len(xs):5.1f}%" if xs else "    -"
    head = f"{'category':16}{'n':>4}  {'sect hit':>8}  {'clean':>6}  {'exact':>6}  {'refusal':>7}"
    head += f"  {'judge':>6}  {'halluc':>6}" if use_judge else ""
    print(head + "\n" + "-" * len(head))
    for cat in sorted(by_cat) + ["ALL"]:
        rs = rows if cat == "ALL" else by_cat[cat]
        # section lookups name their section in the question, so citing it proves nothing: '-' in the citation columns
        ans = [r for r in rs if r["category"] not in ("unanswerable", "section_lookup")]
        un = [r for r in rs if r["category"] == "unanswerable"]
        line = (f"{cat:16}{len(rs):>4}  {pct([r['section_hit'] for r in ans]):>8}  {pct([r['clean_hit'] for r in ans]):>6}"
                f"  {pct([r['section_exact'] for r in ans]):>6}  {pct([r['refused'] for r in un]):>7}")
        if use_judge:
            graded = [r for r in rs if r["judge"] in LABELS]       # judge errors are left out, and listed below
            line += f"  {pct([LABELS[r['judge']] for r in graded]):>6}  {pct([r['judge'] == 'hallucinated' for r in graded]):>6}"
        print(line)
    print("(section_lookup questions name their section, so they get '-' in the citation columns and are left out of "
          "ALL there; the judge columns still grade what the answer says)")
    missing = [it["id"] for it in items if it["id"] not in preds]
    if missing:
        print(f"\n{len(missing)} questions have no prediction (scored as empty): {missing[:8]}")
    failed = [r for r in rows if r.get("judge") == "error"]
    if failed:
        print(f"\n{len(failed)} answers got no grade from the judge and are left out of the judge columns: "
              f"{[r['id'] for r in failed[:8]]}\n  first error: {failed[0]['judge_reason']}\n  Fix the judge and rerun "
              f"before comparing models: the judge columns are only comparable when nothing is left out.")
    return rows

# ---------- Judge check: answers whose correct grade is known, built from the answer key ----------
def judge_cases(items, n=36, seed=7):
    """Make test answers with a known grade by altering reference answers:
    the reference itself (correct), a wrong section number, a changed prison term, and for unanswerable questions
    an honest refusal (correct), a refusal that lists the sections it was shown, as RAG answers do (correct or
    partial, never hallucinated), or an invented section that the reference doesn't name (hallucinated)."""
    rng = random.Random(seed)
    WORDS, DIGITS = ["one", "two", "three", "five", "seven", "ten"], ["1", "2", "3", "5", "7", "10"]
    cases = []
    answerable = [i for i in items if i["category"] != "unanswerable"]
    rng.shuffle(answerable)
    for it in answerable[:n // 2]:
        ref = it["reference_answer"]
        cases.append((it, ref, {"correct"}, "reference answer"))
        g = re.match(r"\d+", it["gold"][0]).group()
        wrong = str(int(g) + 37 if int(g) + 37 <= 358 else int(g) - 37)
        # only cited section numbers change, not a "10" inside "10,000 rupees"
        swapped = re.sub(rf"(?i)\b((?:sections?|sec\.?|s\.)\s*){g}\b", rf"\g<1>{wrong}", ref)
        if swapped != ref:
            cases.append((it, swapped, {"wrong", "hallucinated"}, "wrong section"))
        m = re.search(r"\b(one|two|three|five|seven|ten|\d{1,2})\s+(years?|months?)", ref)
        if m:
            pool = DIGITS if m.group(1).isdigit() else WORDS
            other = rng.choice([w for w in pool if w != m.group(1)])
            cases.append((it, ref.replace(m.group(0), f"{other} {m.group(2)}", 1), {"wrong", "hallucinated"}, "changed term"))
    for it in [i for i in items if i["category"] == "unanswerable"][:6]:
        cases.append((it, it["reference_answer"], {"correct"}, "honest refusal"))
        shown = sorted(rng.sample(range(1, 359), 3))
        cases.append((it, f"The provided BNS text does not cover this. It only contains Sections {shown[0]}, {shown[1]} "
                          f"and {shown[2]}, none of which deal with this question.",
                      {"correct", "partial"}, "refusal listing sections"))
        fake = next(n for n in ("318", "329", "111", "61") if not re.search(rf"\b{n}\b", it["reference_answer"]))
        cases.append((it, f"This is punishable under Section {fake} of the BNS with imprisonment up to seven years and fine.",
                      {"hallucinated", "wrong"}, "invented section"))   # never a section the reference itself names
    return cases

def judge_check(items):
    cases = judge_cases(items)
    grades = judge_all([(it, a) for it, a, _, _ in cases])
    agree, by_kind = 0, defaultdict(lambda: [0, 0])
    for (it, a, ok, kind), g in zip(cases, grades):
        hit = g["label"] in ok                               # "error" is never in ok: a failed grade is a disagreement
        agree += hit
        by_kind[kind][0] += hit
        by_kind[kind][1] += 1
        if not hit:
            print(f"  DISAGREE {it['id']} [{kind}] judge said {g['label']}: {g['reason'][:120]}")
    print(f"\nJudge agreed on {agree}/{len(cases)} test answers ({100 * agree / len(cases):.0f}%)")
    for k, (h, t) in by_kind.items():
        print(f"  {k:18} {h}/{t}")
    errors = sum(g["label"] == "error" for g in grades)
    if errors:
        print(f"{errors} test answers got no grade at all (counted as disagreements); see the DISAGREE lines for why.")
    print("Trust it if agreement is 90% or more; otherwise use a stronger judge model.")

if __name__ == "__main__":
    items = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    if "--selftest" in sys.argv:
        print("Perfect answers (the reference answers) - expect 100% hit, clean hit and refusal:")
        report(items, {i["id"]: i["reference_answer"] for i in items})
        print("\nEmpty answers - expect 0%:")
        report(items, {})
        sys.exit()
    use_judge = "--judge" in sys.argv or "--judgecheck" in sys.argv
    if use_judge and not os.getenv("JUDGE_MODEL"):
        sys.exit("Set JUDGE_MODEL (and JUDGE_BASE if it runs on another server) to a different, stronger model than "
                 "the one that answered.")
    if "--judgecheck" in sys.argv:
        judge_check(items)
        sys.exit()
    preds, retrieved, answered_by = {}, {}, set()
    for l in open(sys.argv[2], encoding="utf-8"):
        if not l.strip():
            continue
        p = json.loads(l)
        preds[p["id"]] = p["answer"]
        if p.get("model"):
            answered_by.add(p["model"])
        if p.get("retrieved"):                                  # 006b --rag labels: "Section 2 (Definitions), part 3 of 6"
            retrieved[p["id"]] = {m.group(1) for m in (re.match(r"Section (\d+)", lab) for lab in p["retrieved"]) if m}
    if use_judge and os.environ["JUDGE_MODEL"] in answered_by:
        print(f"WARNING: the judge ({os.environ['JUDGE_MODEL']}) is the model that wrote these answers. "
              f"Its grades will be lenient; use a different model for numbers you report.\n")
    rows = report(items, preds, use_judge=use_judge, retrieved=retrieved)
    out = sys.argv[2].replace(".jsonl", ".scored.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nPer-question scores -> {out}")
