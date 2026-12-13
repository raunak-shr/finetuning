"""Step 4: build the fact inventory from sections.jsonl.

Rule pass (always):  python scripts/004_build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl
LLM pass (optional): add --llm to split long units into atomic facts with any OpenAI-compatible server
                     (vLLM on Kaggle; Ollama on the laptop for prompt debugging). Set LLM_BASE and LLM_MODEL.

LLM answers are saved to llm_splits.json next to the output, after every call, so a stopped session
resumes where it left off. Runs without --llm read that file too: copy it from Kaggle and the laptop
rebuilds the same facts with no GPU. Calls that failed are retried on the next --llm run; delete an
entry (or the file) to ask again for a split that was rejected.
"""
import hashlib, json, os, re, sys

src, out = sys.argv[1], sys.argv[2]
USE_LLM = "--llm" in sys.argv
LONG = 600                                     # units longer than this get the LLM split
MIN_WORDS = 5                                  # shortest piece an LLM split may contain
CACHE = os.path.join(os.path.dirname(os.path.abspath(out)), "llm_splits.json")
LLM_BASE = os.getenv("LLM_BASE", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")

ILL = r"Illustrations?\.{0,2}\s*[-–—]*\s*(?=[A-Z(]|$)"   # a header, not "Illustration of ..." inside a sentence
NEW_UNIT = re.compile(rf"^(\(\d+[A-Z]?\)|\([a-z]{{1,4}}\)|\([A-Z]\)|Explanation|Exception|Provided|Nothing is an offence|{ILL})")
MARKER = re.compile(r"^\((\d+[A-Z]?|[a-z]{1,4}|[A-Z])\)")     # (1) (2A) (a) (iv) (A)

# Long units split by rule at sentence or clause boundaries, where no LLM is needed. Each entry lists
# the words that open every piece after the first; the split must still pass accept().
RULE_SPLITS = {
    (87, "main"): ["and whoever, by means of criminal intimidation"],
    (314, "Expl2"): ["but he is guilty of the offence above defined", "What are reasonable means",
                     "It is not necessary that the finder"],
}
ILL_HEAD = re.compile(rf"^{ILL}")

def norm(s):
    return " ".join(s.split())

# ---------- 1. Split a section into structural units ----------
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]
FIRST = {"num": "1", "alpha": "a", "roman": "i", "upper": "A"}
SPECIAL = ("explanation", "exception", "proviso", "illustration")
SUFFIXED = []                                    # labels that needed a count to stay unique

def types_of(tok):
    """List types a marker can belong to: (i), (v) and (x) can be a letter or a Roman numeral."""
    if tok[0].isdigit():
        return ["num"]
    if tok.isupper():
        return ["upper"]                         # (A) (B) (C), used only in S.335
    return [t for t, ok in (("alpha", len(tok) == 1), ("roman", tok in ROMAN)) if ok]

def follows(typ, prev, tok):
    """True if tok is the item right after prev in a list of this type."""
    if typ == "num":
        a, b = int(re.match(r"\d+", prev).group()), int(re.match(r"\d+", tok).group())
        return tok != prev and b in (a, a + 1)    # "2A" may follow "2"
    if typ in ("alpha", "upper"):
        return len(tok) == 1 and ord(tok) == ord(prev) + 1
    return tok in ROMAN and prev in ROMAN and ROMAN.index(tok) == ROMAN.index(prev) + 1

def units_of(sec):
    lines = [l.strip() for l in sec["text"].split("\n") if l.strip()]
    merged = []
    for l in lines:                              # a line that doesn't open a new unit continues the last one
        if merged and not NEW_UNIT.match(l):
            merged[-1] += " " + l
        else:
            merged.append(l)

    # Place each unit in the section's structure with a stack of open nodes. A node is a list item
    # ("num" (1), "alpha" (a), "roman" (i)) or a special block (explanation, exception, proviso, illustration).
    units, stack, main, seen = [], [], None, {}

    def attach_point():
        """Explanations, provisos and illustrations belong to the open numbered exception, else to the subsection.
        Numbered exceptions (S.101, S.356) each carry their own; after a lone "Exception.-" the text that
        follows is about the main provision again (S.126, S.249)."""
        for d in range(len(stack) - 1, -1, -1):
            if stack[d]["kind"] == "exception" and re.match(r"Exc\d", stack[d]["part"]):
                return d + 1
        return 1 if stack and stack[0]["typ"] == "num" else 0

    def label_of(part):
        full = "".join(n["part"] for n in stack) + part
        seen[full] = seen.get(full, 0) + 1
        if seen[full] > 1:                       # a second unnumbered proviso etc. -> "Proviso2"
            part, full = f"{part}{seen[full]}", f"{full}{seen[full]}"
            SUFFIXED.append(f"S{sec['section']}:{full}")
        return part, full

    for i, u in enumerate(merged):
        inherits = False
        m = MARKER.match(u)
        if ILL_HEAD.match(u):
            del stack[attach_point():]
            part, label = label_of("Ill")
            stack.append({"typ": None, "part": part, "kind": "illustration", "text": ""})
            u = ILL_HEAD.sub("", u, count=1).strip()
            if not u:
                continue                         # bare "Illustrations." header
            m = MARKER.match(u)
            if not m:                            # unlettered illustration
                units.append({"kind": "illustration", "label": label, "text": u, "context": None})
                continue
        if m:
            tok = m.group(1)
            types = types_of(tok)
            prev = None                                     # the item before this one in the same list
            for d in range(len(stack) - 1, -1, -1):          # next item of an open list?
                if stack[d]["typ"] in types and follows(stack[d]["typ"], stack[d]["tok"], tok):
                    typ, prev = stack[d]["typ"], stack[d]
                    del stack[d:]
                    break
            else:                                # a first item, (1) (a) (i), opens a new list under the current node
                typ = next((t for t in types if FIRST[t] == tok), None)
                if typ is None:                  # out of sequence: continue the nearest list of the same type
                    d = next((d for d in range(len(stack) - 1, -1, -1) if stack[d]["typ"] in types), None)
                    typ = stack[d]["typ"] if d is not None else (types or ["alpha"])[0]
                    if d is not None:
                        del stack[d:]
            block = next((n["kind"] for n in reversed(stack) if n["kind"] in SPECIAL), None)
            kind = block or ("provision" if typ == "num" and not stack else "clause")
            context = None
            if kind not in ("provision", "illustration"):
                start = next((d for d, n in enumerate(stack) if n["kind"] in SPECIAL), 0)
                chain = [n["text"] for n in stack[start:] if n["text"]]
                if main and not (stack and stack[0]["typ"] == "num") and start == 0:
                    chain = [main] + chain       # list hanging directly off the section's lead-in
                context = " ".join(chain) or None
            # "shall be punished,— (a) with imprisonment ...; (b) with ...": the penalty verb sits in the lead-in
            # or in item (a), and later items carry only "with imprisonment ...". Such items inherit it.
            lead = norm(stack[-1]["text"] if stack else (main or ""))
            inherits = bool(TRIGGER.search(lead) or re.search(r"\bshall[\s,]*[-–—.]*$", lead) or (prev and prev["pen"]))
            pen = bool(TRIGGER.search(norm(u)) or (inherits and INHERITED.search(norm(u))))
            part, label = label_of(f"({tok})")
            stack.append({"typ": typ, "tok": tok, "part": part, "kind": kind, "text": u, "pen": pen})
            if sec["section"] == 63 and typ == "roman" and label.startswith("(d)("):
                label = label[3:]                # the seven circumstances apply to all of (a)-(d), but the PDF
                                                 # runs their lead-in onto the end of (d); context keeps that lead-in
        elif i == 0:                             # lead-in text before any marker
            main = u
            kind = "exception" if u.startswith("Nothing is an offence") else "provision"
            label, context = ("Exc" if kind == "exception" else "main"), None
        else:
            if u.startswith("Explanation"):
                kind, part = "explanation", "Expl" + re.match(r"Explanation\s*(\d*)", u).group(1)
            elif u.startswith("Exception") or u.startswith("Nothing is an offence"):
                m_exc = re.match(r"Exception\s*(\d*)", u)
                kind, part = "exception", "Exc" + (m_exc.group(1) if m_exc else "")
            elif u.startswith("Provided"):
                kind, part = "proviso", "Proviso"
            else:                                # not expected: NEW_UNIT only starts units with the cases above
                kind, part = "provision", "main"
            if kind == "exception":              # exceptions are siblings of each other
                del stack[(1 if stack and stack[0]["typ"] == "num" else 0):]
            else:
                del stack[attach_point():]
            part, label = label_of(part)
            stack.append({"typ": None, "part": part, "kind": kind, "text": u})
            context = None
        units.append({"kind": kind, "label": label, "text": u, "context": context, "inherits": inherits})
    return units

# ---------- 2. Tag what each unit is about ----------
NUM = r"(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|twenty|\d+)"
UNIT = r"(years?|months?|days?)"
# A penalty starts at one of these. "punishable with" alone is left out: "an offence punishable with
# death" names the penalty of another offence, not of this one.
TRIGGER = re.compile(r"(?<!not )\bbe punished\b|\bshall (?:also )?be punishable\b|\bshall be liable to (?:imprisonment|fine)\b"
                     r"|\bshall be subject (?:for [^,;]{1,60} )?to imprisonment\b|\bthe imprisonment may (?:be )?extend(?:ed)? to\b", re.I)
# The start of an inherited penalty: "with imprisonment ..." that does not describe another offence.
INHERITED = re.compile(r"(?<!punishable )(?<!punished )\bwith (?:imprisonment|rigorous|simple|fine\b|death)", re.I)
# Where one case can end and the next begin.
BREAK = re.compile(r";|:(?=\s|$)|\.(?=\s|$)|,?\s+and,?\s+(?=if\b|where\b|when\b|in the event of\b|in case of\b|be punished\b)"
                   r"|,\s+(?=if\b|in the event of\b|in case of\b)", re.I)
# A piece with no trigger that still opens a new penalty: "; or with imprisonment ...", "in the event of a second ...".
ALT = re.compile(r"^[\s,;]*(?:and,?\s+)?(?:or with|in the event of a second|in case of second|on a second)\b", re.I)
# A bare "means" is left out: it also matches "by means of", "lawful means", "A means to repay".
DEFINITION = re.compile(r'is said to|["“][^"”]+["”]\s*(?:means|denotes|includes|shall (?:mean|include))\b'
                        r"|\b(?:word|expression|term)s?\b[^.;]{0,40}?\bmeans\b"   # "the word offence means"
                        r"|(?:^|[.—–-]\s*)[A-Z][a-z]+ means\b"                    # "Explanation 2.—Consent means"
                        r"|\bdenotes\b|is called")

def punishment_cases(text, inherits=False):
    """Split a unit into penalty cases, e.g. first conviction / repeat conviction, and parse each penalty."""
    trigger = TRIGGER if TRIGGER.search(text) or not inherits else INHERITED
    cuts = [0] + [m.start() for m in BREAK.finditer(text)] + [len(text)]
    pieces = [text[a:b] for a, b in zip(cuts, cuts[1:]) if text[a:b]]
    cases, cur = [], None                        # cur = {"text": ..., "penalty": ...}
    pending = ""                                 # condition text waiting for its penalty
    for p in pieces:
        trig = trigger.search(p)
        alt = None if trig else ALT.match(p)
        if alt and cur and alt.group(0).strip(" ,;").startswith("or with") and not cur.get("tail"):
            cur["text"] += p                     # "...; or with fine, or with both": same penalty, another option
            cur["penalty"] += p
        elif trig or (alt and cur):
            if cur:
                cases.append(cur)
            start = trig.start() if trig else alt.end()
            cur = {"text": pending + p, "penalty": p[start:]}
            pending = ""
        elif cur and not re.match(r"^[\s,;]*and\b", p):
            cur["text"] += p                     # trailing condition of the current case (", if the act ...")
            cur["tail"] = cur.get("tail") or bool(re.match(r"^[\s,]*if\b", p))
        else:
            pending += p                         # condition of the next case, or text before the first penalty
    if cur:
        cur["text"] += pending                   # no further penalty followed
        cases.append(cur)
    out = []
    for c in cases:
        pen = c["penalty"].lower()
        mx = [" ".join(x) for x in re.findall(rf"(?:may extend to|may be extended to|not exceeding) {NUM} {UNIT}", pen)]
        mn = [" ".join(x) for x in re.findall(rf"not be less than {NUM} {UNIT}", pen)]
        fmax = [norm(f) + " rupees" for f in re.findall(r"fine (?:which may extend to|not exceeding) ([\w\s,-]+?) rupees", pen)]
        fmin = [norm(f) + " rupees" for f in re.findall(r"fine which shall not be less than ([\w\s,-]+?) rupees", pen)]
        out.append({
            "text": norm(c["text"].strip(" ,;:")),
            "death": bool(re.search(r"\b(?:with|or|of) death\b", pen)),
            "life": "imprisonment for life" in pen,
            "community_service": "community service" in pen,
            "min_term": mn[0] if mn else None, "max_term": mx[0] if mx else None,
            "min_fine": fmin[0] if fmin else None, "max_fine": fmax[0] if fmax else None,
            "_extra": len(mx) > 1 or len(mn) > 1 or len(fmax) > 1 or len(fmin) > 1})
    return out

def tag(text, kind, inherits=False):
    t = text.lower()
    tags = []
    cases = [] if kind == "illustration" else punishment_cases(text, inherits)   # illustrations describe examples, not penalties
    if cases:
        tags.append("punishment")
    if DEFINITION.search(text):                  # case-sensitive: "Consent means" yes, "A means to" no
        tags.append("definition")
    if kind in ("exception", "proviso") or "except" in t[:60]:
        tags.append("exception")
    pun = {}
    if cases:
        pun = {"death": any(c["death"] for c in cases), "life": any(c["life"] for c in cases),
               "community_service": any(c["community_service"] for c in cases), "cases": cases}
    return tags, pun

# ---------- 3. Optional LLM split of long units into verbatim atomic facts ----------
def llm_split(unit_text, sec):
    from openai import OpenAI
    client = OpenAI(base_url=LLM_BASE, api_key="none", timeout=600)
    schema = {"type": "object", "required": ["facts"],
              "properties": {"facts": {"type": "array", "items": {"type": "string"}}}}
    prompt = (f"Split this passage from BNS Section {sec['section']} ({sec['title']}) into atomic facts: "
              "each fact is one condition, rule, punishment or definition. Copy every fact WORD FOR WORD "
              "as a continuous span of the passage, in the order they appear. Do not paraphrase, merge or "
              f"skip anything. Each fact must be a meaningful clause of at least {MIN_WORDS} words: keep a "
              "subject with its verb rather than splitting single words off.\n\n" + unit_text)
    # Qwen3-family chat templates think by default: thousands of reasoning tokens, then often an empty
    # answer. Ollama turns thinking off with reasoning_effort "none" and ignores chat_template_kwargs;
    # vLLM uses chat_template_kwargs and may reject reasoning_effort "none". 11434 is Ollama's port.
    no_think = ({"reasoning_effort": "none"} if ":11434" in LLM_BASE
                else {"chat_template_kwargs": {"enable_thinking": False}})
    r = client.chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=2048,      # the cap stops a runaway answer
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": "facts", "schema": schema}},
        extra_body=no_think)
    return json.loads(r.choices[0].message.content)["facts"]

def accept(unit_text, spans):
    """Keep an LLM split only if every piece is verbatim, the pieces come in order without overlapping,
    each has at least MIN_WORDS words and ends at a sentence or clause boundary (. ; :) or at the end
    of the unit, and together they cover at least 98% of the unit. Otherwise return None and the unit
    stays whole: a bad split is worse than a long fact. The boundary rule matters most: cutting one
    sentence at its commas gives phrases ("Whoever, being a public servant,"), not facts."""
    base, pos, pieces = norm(unit_text), 0, []
    for s in spans:
        s = norm(s)
        i = base.find(s, pos) if s else -1
        if i < 0 or len(s.split()) < MIN_WORDS:
            return None
        if i + len(s) < len(base) and not re.search(r"[.;:][\s\-–—]*$", s):
            return None
        pieces.append(s)
        pos = i + len(s)
    if len(pieces) < 2 or coverage(unit_text, pieces) < 0.98:
        return None
    return pieces

def unit_key(text):
    """Cache key: changes when the unit's text changes (e.g. after a parser fix), so stale splits are not reused."""
    return hashlib.sha1(norm(text).encode("utf-8")).hexdigest()[:16]

def save_cache(cache):
    tmp = CACHE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, CACHE)                       # never leave a half-written file if the session stops

def coverage(unit_text, spans):
    """Share of the unit's non-space characters covered by spans found verbatim in it."""
    base = norm(re.sub(rf"(?m)^\s*{ILL}", " ", unit_text))      # "Illustrations." headers are not facts
    hit = [False] * len(base)
    for s in spans:
        s = norm(s)
        i = base.find(s)
        while s and i >= 0:                      # mark every occurrence (provisos repeat word for word)
            for k in range(i, i + len(s)):
                hit[k] = True
            i = base.find(s, i + 1)
    chars = [h for h, c in zip(hit, base) if c != " "]
    return sum(chars) / max(1, len(chars))

# ---------- 4. Build the inventory ----------
sections = [json.loads(l) for l in open(src, encoding="utf-8")]
cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
facts, ambiguous, rules_used = [], [], []
llm = {"used": 0, "rejected": 0, "failed": 0, "calls": 0}
for sec in sections:
    n = 0
    for u in units_of(sec):
        pieces = [u["text"]]
        rule = RULE_SPLITS.get((sec["section"], u["label"]))
        if rule:
            text = norm(u["text"])
            cuts = [0] + [text.index(w) for w in rule] + [len(text)]   # ValueError if the text has changed
            pieces = accept(u["text"], [text[a:b] for a, b in zip(cuts, cuts[1:])])
            assert pieces, f"rule split of S{sec['section']} {u['label']} no longer passes accept()"
            rules_used.append((sec["section"], u["label"]))
        elif len(u["text"]) > LONG and u["kind"] != "illustration":
            key = unit_key(u["text"])
            if USE_LLM and "spans" not in cache.get(key, {}):          # not asked yet, or the last call failed
                entry = {"section": sec["section"], "label": u["label"], "model": LLM_MODEL}
                try:
                    entry["spans"] = llm_split(u["text"], sec)
                except Exception as e:
                    entry["error"] = str(e)[:300]
                    print(f"S{sec['section']} {u['label']}: LLM split failed ({e})")
                cache[key] = entry
                llm["calls"] += 1
                save_cache(cache)
            entry = cache.get(key)
            if entry and "spans" in entry:
                ok = accept(u["text"], entry["spans"])
                if ok:
                    pieces = ok
                    llm["used"] += 1
                else:
                    llm["rejected"] += 1         # keep the whole unit rather than a bad split
            elif entry:
                llm["failed"] += 1
        for k, p in enumerate(pieces):
            n += 1
            label = f"{u['label']}#{k + 1}" if len(pieces) > 1 else u["label"]
            # a piece after the first leans on the text before it ("but he is guilty of the offence above defined")
            context = " ".join(x for x in [u["context"]] + [norm(q) for q in pieces[:k]] if x) or None
            tags, pun = tag(norm(p), u["kind"], u.get("inherits"))   # normalise first: the PDF has double spaces ("be  punished")
            for c in pun.get("cases", []):
                if c.pop("_extra"):              # two terms in one case: a split between cases was missed
                    ambiguous.append(f"S{sec['section']}-F{n}")
            facts.append({
                "id": f"S{sec['section']}-F{n}", "section": sec["section"], "title": sec["title"],
                "chapter": sec["chapter"], "label": label, "kind": u["kind"], "tags": tags,
                "punishment": pun or None, "context": context, "text": norm(p),
                "long": len(p) > LONG, "needs_split": len(pieces) == 1 and len(p) > LONG and u["kind"] != "illustration"})

# ---------- 5. Validate: every section fully covered, every fact verbatim ----------
by_sec = {}
for f in facts:
    by_sec.setdefault(f["section"], []).append(f["text"])
worst = min((coverage(s["text"], by_sec.get(s["section"], [])), s["section"]) for s in sections)
assert all(f["text"] in norm(s["text"]) for s in sections for f in facts if f["section"] == s["section"]), "non-verbatim fact"
assert set(rules_used) == set(RULE_SPLITS), f"rule splits not applied (label changed?): {set(RULE_SPLITS) - set(rules_used)}"
kinds = {}
for f in facts:
    kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
print(f"{len(facts)} facts from {len(sections)} sections | lowest section coverage: {worst[0]:.1%} (S{worst[1]})")
print("by kind:", kinds)
pun = [f["punishment"] for f in facts if f["punishment"]]
print(f"punishment facts: {len(pun)} ({sum(len(p['cases']) > 1 for p in pun)} with several cases) | "
      f"death: {sum(p['death'] for p in pun)} | life: {sum(p['life'] for p in pun)} | "
      f"cases with two terms or fines (missed split): {ambiguous}")
print(f"labels that needed a count suffix: {len(SUFFIXED)} {SUFFIXED}")
print(f"still long, need LLM split: {sum(f['needs_split'] for f in facts)}")
if USE_LLM or cache:
    print(f"LLM splits used: {llm['used']} | rejected, unit kept whole: {llm['rejected']} | failed calls: {llm['failed']} "
          f"| calls this run: {llm['calls']} | cache: {CACHE}")

with open(out, "w", encoding="utf-8") as fh:
    for f in facts:
        fh.write(json.dumps(f, ensure_ascii=False) + "\n")