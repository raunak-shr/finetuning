"""Step 2: split the BNS PDF into one record per section.

python scripts/002_parse_bns.py "data/raw/BNS- ENG_compressed.pdf" data/interim/sections.jsonl
Strips running headers, page numbers and the commencement footnote, and fixes quirks of this copy of the PDF.
Fails unless it finds sections 1-358 in order, each with a non-empty body.
"""
import json, re, sys
import pymupdf  # pip install pymupdf

pdf, out = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
text = "\n".join(p.get_text() for p in doc)

# 1. Strip running headers, page numbers and footnotes
text = re.sub(r"^NO\. 45 OF 2023\s+BHARATIYA NYAYA SANHITA, 2023\s+25th December, 2023\s*$", "", text, flags=re.M)
text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.M) # remove lines with just a page number
text = re.sub(r"^\d+\. 1st July, 2024.*?3\(ii\)\.\s*$", "", text, flags=re.M | re.S)
text = text.replace("such date1 as", "such date as")        # footnote marker in S.1
text = text.replace("CHAPTER IIl", "CHAPTER III")           # typo in this copy of the PDF

# 2. Find chapters and sections (titles can wrap onto a second line)
chap_re = re.compile(r"^CHAPTER ([IVXL]+)\s*\n\s*((?:[^\na-z]+\n)+)", re.M)   # title = following ALL-CAPS lines
sub_re = re.compile(r"^(Of [^\n]+?)\s*\n(?=\s*Section\s+\d)", re.M)          # sub-headings like "Of theft"
sec_re = re.compile(
    r"^Section\s+(\d+)\.\s+((?:.|\n){1,300}?)"   # number + title (may wrap, even one word per line)
    r"(?:\.\s*[-–—]+\s*|\.\s*\n(?=\())",         # ends at ".-" / ". –", or "." just before "(1)"
    re.M)

chapters = [(m.start(), m.group(1), " ".join(m.group(2).split())) for m in chap_re.finditer(text)]
subs = [(m.end(), m.group(1).strip()) for m in sub_re.finditer(text)]
secs = list(sec_re.finditer(text))

def sub_at(pos):
    ch_start = max([c[0] for c in chapters if c[0] < pos], default=0)
    cur = None
    for end, title in subs:
        if ch_start < end <= pos:                    # sub-headings reset at each chapter
            cur = title
    return cur

def chapter_at(pos):
    cur = (None, None)
    for start, num, title in chapters:
        if start < pos:
            cur = (num, title)
    return cur

records = []
for i, m in enumerate(secs):
    end = secs[i + 1].start() if i + 1 < len(secs) else len(text)
    body = text[m.end():end]
    body = chap_re.sub("", body)                     # drop a chapter heading that sits between sections
    body = sub_re.sub("", body)                      # and a sub-heading that belongs to the next section
    body = re.sub(r"\n\s*Of [^\n]+\s*$", "", body)   # (also when it is the last line of the body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\b((?:sub-)?(?:sections?|clauses?))\n(?=\()", r"\1 ", body)   # "sub-section\n(1)" is a reference, not a new unit
    body = re.sub(r"(?<=[.;]) (?=\(\d+[A-Z]?\) [A-Za-z])", "\n", body)            # item run onto the previous line (S.144, S.178)
    body = re.sub(r"(?<![.:;\-–])\n(?!\(|Explanation|Illustration|Exception|Provided)", " ", body)
    body = re.sub(r"\n{2,}", "\n", body).strip()
    ch_num, ch_title = chapter_at(m.start())
    records.append({
        "section": int(m.group(1)),
        "title": " ".join(m.group(2).split()),
        "chapter": ch_num,
        "chapter_title": ch_title,
        "sub_heading": sub_at(m.start()),
        "text": body,
        "has_illustration": "Illustration" in body,
        "has_explanation": "Explanation" in body,
        "has_exception": "Exception" in body,
    })

# 3. Validate
nums = [r["section"] for r in records]
assert nums == list(range(1, 359)), f"section sequence broken: {len(nums)} found"
assert all(r["text"] for r in records), "empty section body"
print(f"OK: {len(records)} sections, {len({r['chapter'] for r in records})} chapters")

with open(out, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")