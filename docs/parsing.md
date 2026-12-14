# Parsing the BNS and building the fact inventory

Steps 2 to 4 of the [pipeline](../README.md#pipeline). The commands are in the README.

## Step 2 — parse the BNS

`002_parse_bns.py` writes one record per section: `section`, `title`, `chapter`, `chapter_title`, `sub_heading` (e.g. "Of theft"), `text`, and flags for illustrations, explanations and exceptions. The script strips running headers, page numbers and the commencement footnote. It also handles quirks in this copy of the PDF: a footnote marker in S.1, the typo "CHAPTER IIl", headings split one word per line, lines that wrap in the middle of a cross-reference (a line ending "sub-section" and the next starting "(1), whoever…"), which would otherwise be read as a new subsection, and two subsections run onto the end of the previous line (S.144, S.178).

## Step 3 — parse the IPC mapping

`003_parse_mapping.py` writes one record per table row, kept at subsection level (`103 (1)` → IPC 302). The script merges rows split across pages, expands ranges like "230 to 232", and marks rows with no IPC equivalent (`is_new`). The "new" flag is the table's own view: e.g. S.152 is marked new, though it is often compared with IPC 124A.

## Step 4 — build the fact inventory

Each fact is a verbatim unit (subsection, clause, explanation, illustration, exception or proviso) with an ID numbered in order within its section (`S303-F4`), a label giving its place in the section's structure, tags (punishment / definition / exception), punishment details, and the lead-in `context` that list items need. Labels follow nesting: `(28)(k)(i)` is item (i) of clause (k) of subsection (28), `(2)Expl(a)` is item (a) of the Explanation to subsection (2), and `Exc1Ill(a)` is illustration (a) of Exception 1. A unit split into pieces gets `#1`, `#2`… (`Expl2#3`), and each piece after the first carries the text before it as `context`. The script fails if any fact isn't verbatim, and reports coverage per section.

Punishment details are split into cases, because one provision often sets different penalties for different situations. S.303(2) has two: up to three years for theft, and one to five years on a second or subsequent conviction. Each case has its verbatim `text` and `death`, `life`, `community_service`, `min_term`, `max_term`, `min_fine` and `max_fine`, read only from the penalty itself. "Abets an offence punishable with death" doesn't set `death`, because that death penalty belongs to the other offence. Illustrations get no punishment details.

### The LLM pass (`--llm`)

Add `--llm` to split the 32 units longer than 600 characters into atomic facts using any OpenAI-compatible server (vLLM on Kaggle, or Ollama locally for prompt debugging). A split is kept only if every piece is verbatim, the pieces come in order without overlapping, each has at least five words and ends at `.`, `;` or `:` (or at the end of the unit), and together they cover at least 98% of the unit. Otherwise the unit stays whole.

```powershell
$env:LLM_BASE="http://localhost:8000/v1"; $env:LLM_MODEL="<model served by vLLM>"
python scripts/004_build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl --llm
```

In practice the LLM pass has nothing worth doing for this Act, and the rule pass doesn't need it. Of the 32 units still over 600 characters, 28 are single sentences: cutting one at its commas gives phrases like "Whoever, being a public servant," that aren't facts on their own. The other four (S.55, S.56, S.105, S.339) are already divided into punishment cases. Their sub-structure is left to Q&A generation, which reads the whole unit. The two units that did need splitting, S.87 and S.314 Explanation 2, are split by rule (`RULE_SPLITS` in the script), and S.335's (A)/(B)/(C) structure is parsed directly.

LLM answers are saved to `llm_splits.json` next to the output after every call, so a stopped Kaggle session resumes where it left off. Runs without `--llm` read the same file: copy it to the laptop and `facts.jsonl` rebuilds identically with no GPU. The script turns off thinking for Qwen3-family models, which otherwise spend thousands of tokens reasoning and can return an empty answer. It uses `reasoning_effort` for Ollama (port 11434) and `chat_template_kwargs` for anything else, such as vLLM.
