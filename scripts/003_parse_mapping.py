"""Step 3: read the BNS -> IPC comparison table into one record per row.

python scripts/003_parse_mapping.py "data/raw/COMPARISON SUMMARY BNS to IPC.pdf" data/interim/bns_ipc_map.jsonl
Merges rows split across pages, expands IPC ranges like "141 to 145" and marks rows with no IPC counterpart (is_new).
Prints how many of the 358 BNS sections the table covers, IPC cells it could not parse, and rows out of order.
"""
import json, re, sys
import pdfplumber  # pip install pdfplumber

pdf_path, out = sys.argv[1], sys.argv[2]
NEW = {"-", "new", "new sub- section", "new sub-section"}   # "-" = no IPC counterpart

def clean(s):
    return " ".join((s or "").split())

# 1. Read every table row as 4 cells: BNS | Subject | IPC | Summary
rows = []
with pdfplumber.open(pdf_path) as pdf:
    for page_no, page in enumerate(pdf.pages, 1):
        for table in page.extract_tables():
            for r in table:
                cells = [c for c in r if c is not None]   # page 1 has extra empty columns
                if len(cells) != 4 or clean(cells[0]) == "BNS":
                    continue                              # header fragments
                bns, subject, ipc, summary = map(clean, cells)
                if not bns and rows:                      # continuation row (cell split across pages)
                    prev = rows[-1]
                    prev["subject"] = clean(prev["subject"] + " " + subject)
                    prev["ipc_raw"] = clean(prev["ipc_raw"] + " " + ipc)
                    prev["summary"] = clean(prev["summary"] + " " + summary)
                    continue
                rows.append({"bns_raw": bns, "subject": subject, "ipc_raw": ipc,
                             "summary": summary, "page": page_no})

# 2. Normalise the BNS reference: "103 (1)" -> section 103, sub "(1)"
def parse_bns(raw):
    m = re.search(r"(\d+)", raw)
    sec = int(m.group(1))
    if raw.lower().startswith("explanati"):           # "Explanation to section N"
        return sec, "Explanation"
    sub = re.sub(r"\s+", "", raw[m.end():])            # "(1)", "(1)(a)", "(1)/(2)", "(a)"
    sub = re.sub(r"\)([a-z])$", r")(\1)", sub)          # "(1)d" -> "(1)(d)"
    return sec, sub or None

# 3. Normalise the IPC reference into a list of section ids
def parse_ipc(raw):
    low = raw.lower().strip()
    if low in NEW:
        return [], True
    if not low:                                        # blank cell (only the umbrella row for S.2)
        return [], False
    s = re.sub(r"(\d+)-I\b", r"\1I", raw)              # "171-I" -> "171I"
    s = re.sub(r"Explanat ion", "Explanation", s)
    ids = []
    for a, b in re.findall(r"(\d+)\s*to\s*(\d+)", s):  # ranges "141 to 145"
        ids += [str(i) for i in range(int(a), int(b) + 1)]
    s = re.sub(r"\d+\s*to\s*\d+", " ", s)
    s = re.sub(r"\(\d+\)", " ", s)                     # drop sub-section marks like 304B(1)
    s = re.sub(r"Clause-\d+", " ", s)
    ids += re.findall(r"\b\d+[A-Z]{0,2}\b", s)
    seen = []
    for i in ids:
        if i not in seen:
            seen.append(i)
    return seen, "new" in low

records = []
for r in rows:
    sec, sub = parse_bns(r["bns_raw"])
    ipc, is_new = parse_ipc(r["ipc_raw"])
    records.append({"bns_section": sec, "bns_sub": sub, "bns_ref": r["bns_raw"],
                    "subject": r["subject"], "ipc_sections": ipc, "ipc_raw": r["ipc_raw"],
                    "is_new": is_new and not ipc, "summary": r["summary"], "page": r["page"]})

# 4. Validate against the 358 sections
covered = {r["bns_section"] for r in records}
missing = [n for n in range(1, 359) if n not in covered]
bad = [r for r in records if not r["is_new"] and not r["ipc_sections"] and r["ipc_raw"]]
order = [r["bns_section"] for r in records]
backwards = [(a, b) for a, b in zip(order, order[1:]) if b < a]
print(f"{len(records)} rows | BNS sections covered: {len(covered)}/358 | missing: {missing}")
print(f"marked new: {sum(r['is_new'] for r in records)} | unparsed IPC: {[r['bns_ref'] for r in bad]}")
print(f"out-of-order rows: {backwards}")

with open(out, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")