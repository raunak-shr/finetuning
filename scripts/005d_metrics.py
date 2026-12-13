"""Step 5d: score a model's answers against the frozen eval set.

python scripts/005d_metrics.py data/eval/v2/eval.jsonl results/base.jsonl            # rule-based scores
python scripts/005d_metrics.py data/eval/v2/eval.jsonl results/base.jsonl --judge    # + LLM judge (LLM_BASE, LLM_MODEL)
python scripts/005d_metrics.py data/eval/v2/eval.jsonl --selftest                    # check the scorer itself

A predictions file has one line per question: {"id": "E001", "answer": "..."}
"""
import json, os, re, sys
from collections import defaultdict

# ---------- Section references ----------
REF = re.compile(r"\b(?:sections?|sec\.?|s\.)\s*(\d{1,3})((?:\s*\([0-9A-Za-z]{1,4}\))*)", re.I)
IPC_AFTER = re.compile(r"^\s*(?:of\s+(?:the\s+)?|in\s+(?:the\s+)?|,\s*)?(?:IPC|Indian Penal Code)\b", re.I)   # "Section 302 of the IPC"
IPC_BEFORE = re.compile(r"\b(?:IPC|Indian Penal Code)\s*$", re.I)                                                    # "IPC Section 302"

def cited(text):
    """BNS section references in an answer, e.g. {'303(2)', '303'}; IPC references are ignored."""
    refs = set()
    for m in REF.finditer(text or ""):
        if IPC_AFTER.search(text[m.end():m.end() + 40]) or IPC_BEFORE.search(text[max(0, m.start() - 25):m.start()]):
            continue
        num, sub = m.group(1), re.sub(r"\s+", "", m.group(2))
        refs.add(num)
        if sub:
            refs.add(num + sub)
    return refs

REFUSAL = re.compile(r"(not (?:in |under |part of |covered by )?the (?:bns|bharatiya nyaya sanhita)|has no offence|"
                     r"not (covered|dealt with|addressed|an offence|included|found|part of)|does(n't| not) (cover|contain|deal|"
                     r"provide|have|define|include|address|exist)|no (such )?(section|provision|offence)|only 358|"
                     r"outside (the )?(scope|bns)|isn'?t (in|covered|an offence)|there is no|ends at section 358|"
                     r"under (the )?(negotiable|motor vehicles|income-tax|copyright|bharatiya nagarik|bharatiya sakshya|"
                     r"digital personal|sebi|gst))", re.I)

def score_rules(item, answer):
    refs = cited(answer)
    if item["category"] == "unanswerable":
        return {"refused": bool(REFUSAL.search(answer or "")), "cited": sorted(refs)}
    gold = item["gold"]
    hit = any(re.match(r"\d+", g).group() in refs for g in gold)
    exact = any(g in refs for g in gold)
    return {"section_hit": hit, "section_exact": exact, "false_refusal": bool(REFUSAL.search(answer or "")) and not hit,
            "cited": sorted(refs)}

# ---------- Optional LLM judge ----------
LABELS = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "hallucinated": 0.0}
def judge(item, answer):
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("LLM_BASE", "http://localhost:11434/v1"), api_key="none")
    rubric = ("Grade the ANSWER to a question about the Bharatiya Nyaya Sanhita, 2023 against the REFERENCE.\n"
              "correct: same legal substance and the right section; wording may differ.\n"
              "partial: right direction but missing a key point, or right substance with a wrong/missing sub-section.\n"
              "wrong: contradicts the reference or answers a different question.\n"
              "hallucinated: invents a section, punishment, definition or rule that is not in the reference, "
              "or answers confidently when the reference says the BNS does not cover the question.\n")
    msg = (f"{rubric}\nQUESTION: {item['question']}\nREFERENCE: {item['reference_answer']}\n"
           f"KEY POINTS: {'; '.join(item['key_points']) or '-'}\nANSWER: {answer}\n")
    schema = {"type": "object", "required": ["label", "reason"],
              "properties": {"label": {"enum": list(LABELS)}, "reason": {"type": "string"}}}
    r = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "qwen3.5:4b"), temperature=0,
        messages=[{"role": "user", "content": msg}],
        response_format={"type": "json_schema", "json_schema": {"name": "grade", "schema": schema}})
    return json.loads(r.choices[0].message.content)

# ---------- Report ----------
def report(items, preds, use_judge=False):
    rows, by_cat = [], defaultdict(list)
    for it in items:
        ans = preds.get(it["id"], "")
        s = {"id": it["id"], "category": it["category"], **score_rules(it, ans)}
        if use_judge:
            g = judge(it, ans)
            s["judge"], s["judge_reason"] = g["label"], g["reason"]
        rows.append(s)
        by_cat[it["category"]].append(s)

    pct = lambda xs: f"{100 * sum(xs) / len(xs):5.1f}%" if xs else "    -"
    head = f"{'category':16}{'n':>4}  {'sect hit':>8}  {'exact':>6}  {'refusal':>7}"
    head += f"  {'judge':>6}  {'halluc':>6}" if use_judge else ""
    print(head + "\n" + "-" * len(head))
    for cat in sorted(by_cat) + ["ALL"]:
        rs = rows if cat == "ALL" else by_cat[cat]
        ans = [r for r in rs if r["category"] != "unanswerable"]
        un = [r for r in rs if r["category"] == "unanswerable"]
        line = (f"{cat:16}{len(rs):>4}  {pct([r['section_hit'] for r in ans]):>8}  {pct([r['section_exact'] for r in ans]):>6}"
                f"  {pct([r['refused'] for r in un]):>7}")
        if use_judge:
            line += (f"  {pct([LABELS[r['judge']] for r in rs]):>6}  {pct([r['judge'] == 'hallucinated' for r in rs]):>6}")
        print(line)
    missing = [it["id"] for it in items if it["id"] not in preds]
    if missing:
        print(f"\n{len(missing)} questions have no prediction (scored as empty): {missing[:8]}")
    return rows

if __name__ == "__main__":
    items = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    if "--selftest" in sys.argv:
        print("Perfect answers (the reference answers) - expect 100% hit and 100% refusal:")
        report(items, {i["id"]: i["reference_answer"] for i in items})
        print("\nEmpty answers - expect 0%:")
        report(items, {})
        sys.exit()
    preds = {}
    for l in open(sys.argv[2], encoding="utf-8"):
        p = json.loads(l)
        preds[p["id"]] = p["answer"]
    rows = report(items, preds, use_judge="--judge" in sys.argv)
    out = sys.argv[2].replace(".jsonl", ".scored.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nPer-question scores -> {out}")
