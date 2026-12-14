# BNS fine-tuning

A practice project for fine-tuning a small LLM to answer questions about the **Bharatiya Nyaya Sanhita, 2023 (BNS)**, India's criminal code that replaced the Indian Penal Code on 1 July 2024. The pipeline built here (parse → fact inventory → eval set → synthetic Q&A → QLoRA → evaluate against RAG) will later be reused for **technical manuals**.

The main question this project answers: on a closed, structured document, how do **fine-tuning**, **RAG**, and the two **combined** (including RAFT) compare on factual accuracy, citation of the right section, and refusing questions the document doesn't cover?

## Project layout

```
finetuning/
├── data/
│   ├── raw/        # source PDFs (not committed if large)
│   ├── interim/    # parsed sections, IPC mapping, fact inventory
│   ├── eval/       # one folder per eval set: plan, review sheets, frozen set and hash, vLLM log
│   │   ├── v1/     # first eval set, retired (see step 5)
│   │   ├── v2/     # first draft of the current plan, replaced by v3 before freezing
│   │   └── v3/     # current eval set, frozen
│   └── train/      # generated, filtered training data
├── results/        # model outputs and scores per run
├── scripts/        # one script per pipeline step, prefixed with its step number (005a_eval_plan.py)
├── main.py
├── pyproject.toml  # managed with uv
└── uv.lock
```

## Source data

| File | What it is |
|---|---|
| `data/raw/BNS- ENG_compressed.pdf` | The enacted Act (No. 45 of 2023, 25 December 2023), 358 sections in 20 chapters. Not the withdrawn Bill No. 121 of 2023, which has different section numbers. |
| `data/raw/COMPARISON SUMMARY BNS to IPC.pdf` | BNS → IPC correspondence table (BPRD / CAPT Bhopal). Semi-official: spot-check against a second chart. |

Official text for spot-checks: [India Code — Bharatiya Nyaya Sanhita, 2023](https://www.indiacode.nic.in/handle/123456789/20062).

## Setup

```powershell
uv sync                      # create .venv from pyproject.toml / uv.lock
uv add pymupdf pdfplumber    # PDF parsing (steps 2–3)
uv add openai rapidfuzz      # LLM calls and fuzzy matching (steps 4, 7, 8)
```

**Local machine** (GTX 1650 Ti, 4 GB VRAM): parsing and prompt debugging only.

```powershell
ollama pull qwen3.5:4b       # keep num_ctx around 4096 to stay inside 4 GB
```

**Kaggle** (all GPU work): Accelerator **GPU T4 x2**, Internet on, phone-verified account. Add `HF_TOKEN` and `WANDB_API_KEY` under Add-ons → Secrets. T4s have no bf16, so everything runs in **fp16**. Sessions stop at 12 hours, so long jobs write checkpoints and can resume. The GPU work runs in the Kaggle notebook [qwen-3-5-4b-instruct](https://www.kaggle.com/code/shreeyanshdas/qwen-3-5-4b-instruct).

## Pipeline

| # | Step | Runs on | Script | Output | Status |
|---|---|---|---|---|---|
| 1 | Setup | Laptop + Kaggle | — | repo, Kaggle Dataset | Done |
| 2 | Parse BNS into sections | Laptop | `scripts/002_parse_bns.py` | `data/interim/sections.jsonl` | Done |
| 3 | Parse BNS → IPC mapping | Laptop | `scripts/003_parse_mapping.py` | `data/interim/bns_ipc_map.jsonl` | Done |
| 4 | Build fact inventory | Laptop (+ LLM) | `scripts/004_build_facts.py` | `data/interim/facts.jsonl` | Done |
| 5 | Write and freeze eval set | You + Kaggle | `scripts/005a_eval_plan.py`, `005b_eval_draft.py`, `005c_eval_freeze.py`, `005d_metrics.py` | `data/eval/v3/plan.jsonl`, `data/eval/v3/review_v3.csv` → `data/eval/v3/eval.jsonl` | v3 frozen, 210 items (v1 retired, v2 replaced) |
| 6 | Baselines (base, base + RAG) | Kaggle | `scripts/006a_retrieval_eval.py`, `006b_run_baseline.py`, scored by `005d_metrics.py` | `results/retrieval_eval.json`, `results/base.jsonl`, `results/base_rag.jsonl` (chunks), `results/base_rag_facts.jsonl` (facts), a `.scored.jsonl` for each | Closed-book and chunk RAG answered; fact RAG and judge not run yet |
| 7 | Generate training Q&A | Laptop (debug) → Kaggle | — | `data/train/raw_qa.jsonl` | To do |
| 8 | Filter, dedupe, fill gaps | Kaggle | — | `data/train/train.jsonl`, `val.jsonl` | To do |
| 9 | QLoRA training | Kaggle | — | LoRA adapter | To do |
| 10 | Evaluate 4 setups | Kaggle | — | `results/` + error log | To do |
| 11 | RAFT | Kaggle | — | RAFT adapter | To do |
| 12 | Export (GGUF → Ollama) | Kaggle → Laptop | — | `bns-4b.gguf` | To do |

The eval set (step 5) is written **before** any training data exists, so nothing in training can leak into the test.

### Step 2 — parse the BNS

```powershell
python scripts/002_parse_bns.py "data\raw\BNS- ENG_compressed.pdf" data/interim/sections.jsonl
# OK: 358 sections, 20 chapters
```

One record per section: `section`, `title`, `chapter`, `chapter_title`, `sub_heading` (e.g. "Of theft"), `text`, and flags for illustrations, explanations and exceptions. The script strips running headers, page numbers and the commencement footnote. It also handles quirks in this copy of the PDF: a footnote marker in S.1, the typo "CHAPTER IIl", headings split one word per line, lines that wrap in the middle of a cross-reference (a line ending "sub-section" and the next starting "(1), whoever…"), which would otherwise be read as a new subsection, and two subsections run onto the end of the previous line (S.144, S.178).

### Step 3 — parse the IPC mapping

```powershell
python scripts/003_parse_mapping.py "data\raw\COMPARISON SUMMARY BNS to IPC.pdf" data/interim/bns_ipc_map.jsonl
# 533 rows | BNS sections covered: 358/358 | missing: []
```

One record per table row, kept at subsection level (`103 (1)` → IPC 302). The script merges rows split across pages, expands ranges like "230 to 232", and marks rows with no IPC equivalent (`is_new`). The "new" flag is the table's own view: e.g. S.152 is marked new, though it is often compared with IPC 124A.

### Step 4 — build the fact inventory

```powershell
python scripts/004_build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl
# 1316 facts from 358 sections | lowest section coverage: 100.0%
```

Each fact is a verbatim unit (subsection, clause, explanation, illustration, exception or proviso) with an ID numbered in order within its section (`S303-F4`), a label giving its place in the section's structure, tags (punishment / definition / exception), punishment details, and the lead-in `context` that list items need. Labels follow nesting: `(28)(k)(i)` is item (i) of clause (k) of subsection (28), `(2)Expl(a)` is item (a) of the Explanation to subsection (2), and `Exc1Ill(a)` is illustration (a) of Exception 1. A unit split into pieces gets `#1`, `#2`… (`Expl2#3`), and each piece after the first carries the text before it as `context`. The script fails if any fact isn't verbatim, and reports coverage per section.

Punishment details are split into cases, because one provision often sets different penalties for different situations. S.303(2) has two: up to three years for theft, and one to five years on a second or subsequent conviction. Each case has its verbatim `text` and `death`, `life`, `community_service`, `min_term`, `max_term`, `min_fine` and `max_fine`, read only from the penalty itself. "Abets an offence punishable with death" doesn't set `death`, because that death penalty belongs to the other offence. Illustrations get no punishment details.

Add `--llm` to split the 32 units longer than 600 characters into atomic facts using any OpenAI-compatible server (vLLM on Kaggle, or Ollama locally for prompt debugging). A split is kept only if every piece is verbatim, the pieces come in order without overlapping, each has at least five words and ends at `.`, `;` or `:` (or at the end of the unit), and together they cover at least 98% of the unit. Otherwise the unit stays whole.

In practice the LLM pass has nothing worth doing for this Act, and the rule pass doesn't need it. Of the 32 units still over 600 characters, 28 are single sentences: cutting one at its commas gives phrases like "Whoever, being a public servant," that aren't facts on their own. The other four (S.55, S.56, S.105, S.339) are already divided into punishment cases. Their sub-structure is left to Q&A generation, which reads the whole unit. The two units that did need splitting, S.87 and S.314 Explanation 2, are split by rule (`RULE_SPLITS` in the script), and S.335's (A)/(B)/(C) structure is parsed directly.

LLM answers are saved to `llm_splits.json` next to the output after every call, so a stopped Kaggle session resumes where it left off. Runs without `--llm` read the same file: copy it to the laptop and `facts.jsonl` rebuilds identically with no GPU. The script turns off thinking for Qwen3-family models, which otherwise spend thousands of tokens reasoning and can return an empty answer. It uses `reasoning_effort` for Ollama (port 11434) and `chat_template_kwargs` for anything else, such as vLLM.

```powershell
$env:LLM_BASE="http://localhost:8000/v1"; $env:LLM_MODEL="<model served by vLLM>"
python scripts/004_build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl --llm
```

### Step 5 — plan, draft and freeze the eval set

```powershell
python scripts/005a_eval_plan.py data/interim/facts.jsonl data/interim/bns_ipc_map.jsonl data/eval/v3/plan.jsonl
```

`005a_eval_plan.py` picks 180 items with a fixed seed (42) and at most two per section. 145 are facts for a model to write questions about. Each category draws from the facts that pass a rule on the step 4 fields:

| Category | Items | Eligible facts | A fact qualifies if it is… |
|---|---|---|---|
| Section lookup | 20 | 346 | the opening provision of a section (label `main` or `(1)`) |
| Reverse lookup | 25 | 464 | a provision or clause in an offence section (S.63 onwards) that carries a punishment |
| Punishment | 25 | 398 | a penalty with a prison term, life or death; fine-only penalties don't count |
| Definition | 25 | 99 | tagged `definition` ("is said to", `"X" means`) |
| Scenario | 30 | 545 | an illustration in an offence section or in Chapter IV (abetment, conspiracy, attempt), or a punished provision in an offence section |
| Exception | 20 | 263 | an exception, proviso or explanation, or an illustration in Chapter III (general exceptions) |

A clause rarely states its own penalty: in S.197(1) only the last clause, (d), says "shall be punished". Clauses with the same lead-in count as one list, so all four carry the punishment. Categories are filled in the order of the table and a fact is used only once. Within a category the picks rotate through the chapters, so every chapter with an eligible fact is represented. The script prints how many facts each category can draw from, and stops if a category can't reach its target.

The other 35 items come from templates: 20 IPC → BNS confusion questions built from the mapping table, and 15 fixed unanswerable questions. The current plan covers all 20 chapters and 132 sections.

`005b_eval_draft.py` sends each of the 145 facts, with the full text of its section, to **Mistral-7B-Instruct-v0.3** (`mistralai/Mistral-7B-Instruct-v0.3`) and gets back JSON with a question, a reference answer of 1–3 sentences, and 1–3 key points a correct answer must contain. Mistral is a different family from the Qwen model that will generate the training data, so the test questions aren't written in the training data's style. Requests go out eight at a time (set `WORKERS` to change it) so vLLM can batch them; the rows still come out in plan order. The gold section doesn't come from the model. The script reads it from the fact's label (in S.303, `(2)` and `(2)Proviso` give 303(2); a label with no subsection, such as `main` or `Expl`, gives just the section number, and so does every section lookup), and the prompt tells the model to cite exactly that, as in "Section 303(2) of the BNS". Missing citations and wrong gold sections were the two fixes the v1 review made most often. Once the model knows the section, it tends to put it in the question too, so every prompt except section lookup forbids section numbers in the question.

Each fact gets up to four tries, with temperature going from 0.4 to 0.85 and output capped at 700 tokens. A try is wasted when the JSON doesn't parse (small models sometimes loop on whitespace inside it) or when the draft fails one of these checks:

- the question names a section, in any category except section lookup;
- the reference answer doesn't cite the gold section;
- the answer is under 60 characters, or the question over 300;
- the answer gives a prison term or fine that the section doesn't. Amounts are compared as numbers, so "5,000 rupees", "Rs. 5,000" and "five thousand rupees" match, and "18 years" matches "eighteen years".

The first draft that passes is kept. If none does, the script keeps the one with the fewest problems. A missing citation doesn't count as one, because the script can add it: when the kept draft doesn't cite its gold, it appends "(Section 303(2) of the BNS.)". Anything still wrong goes in the row's `notes` after "FIX:", and the script lists those rows when it finishes.

To draft on Kaggle (2×T4):

```bash
vllm serve mistralai/Mistral-7B-Instruct-v0.3 --dtype half --max-model-len 8192 \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.9
LLM_BASE=http://localhost:8000/v1 LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.3 WORKERS=32 \
MANUAL_ROWS=data/eval/v2/review_v2.csv \
    python scripts/005b_eval_draft.py data/eval/v3/plan.jsonl data/interim/sections.jsonl data/eval/v3/review_v3.csv
```

With `--max-model-len 8192` the two T4s hold 89,088 tokens of KV cache. The longest prompt in the plan is about 2,100 tokens, and a draft adds at most 700, so 32 requests fit at once. Run a handful of items first: if the server rejects the JSON schema, every row comes back "FIX: draft failed".

The review sheet has 210 rows: the 180 planned items plus 30 rows (`M001`–`M030`) for questions written by hand. The M rows are empty unless `MANUAL_ROWS` names an earlier review sheet; then its M rows are copied over with a blank status, so 005c leaves them out until someone reviews them. Every status in a new sheet is blank, so writing it over a reviewed sheet throws that review away. `source_text` holds the fact each question was drafted from, to check the reference answer against. The 35 template rows come without key points; add them during review. Every row needs a `status` of keep, edit or drop before the set is frozen:

```powershell
python scripts/005c_eval_freeze.py data/eval/v3/review_v3.csv data/eval/v3/eval.jsonl
python scripts/005c_eval_freeze.py --verify data/eval/v3/eval.jsonl   # before every scoring run
```

`005c_eval_freeze.py` keeps the rows marked keep or edit and writes nothing if any of them fails a check: an unknown category, an empty question or answer, a missing gold section, a gold that isn't a BNS section like 303 or 303(2), an unanswerable item with a gold section, a question that names a section number (allowed only in section lookups, and in IPC-confusion and unanswerable questions, which name an IPC or nonexistent section on purpose), or a duplicate question. It saves the SHA-256 of `eval.jsonl` to `eval.sha256`. Once the baselines (step 6) have run, the file must not change.

Each folder under `data/eval/` uses the same file names:

| File | What it is | v1 | v2 | v3 |
|---|---|---|---|---|
| `plan.jsonl` | the 180 items 005a picked | yes | yes | yes, a copy of v2's |
| `review_before_fill.csv` | the review sheet exactly as 005b wrote it | yes | no | yes |
| `review_v1.csv` … `review_v3.csv` | the same sheet with the review's edits | yes | yes | yes |
| `eval.jsonl`, `eval.sha256` | the frozen set and its hash | yes | no | yes |
| `vllm.log` | the vLLM server log from the drafting run | yes | no | yes |

`data/eval/v3/` is the current set. It has the same plan as v2, redrafted on Kaggle with the checks above and 32 requests at a time. Its `vllm.log` covers a six-item test and the full run: 297 requests, all HTTP 200. The full run took about four minutes, generation ran at 200–300 tokens/s, and 58% of prompt tokens came from the prefix cache. 117 of the 145 drafts passed every check. Of the other 28, 27 named their own section and one question ran to 396 characters, past the 300 limit. Questions naming their section, compared with v2:

| Category | v2 | v3 as drafted |
|---|---|---|
| Punishment | 18 of 25 | 3 |
| Definition | 21 of 25 | 10 |
| Scenario | 0 of 30 | 1 |
| Exception | 20 of 20 | 13 |

In `review_v3.csv`, Claude rewrote those 28 questions so that none names a section, runs past 40 words or copies eight words in a row from the Act. Four of their reference answers were wrong and were rewritten too: E073 gave S.158's punishment to the escaped prisoner, when S.158 punishes whoever helps the escape; E095 joined the two ways of committing criminal trespass with "and then"; E099's scenario had no threat of Divine displeasure, which S.354 needs; and E140 only said when a person does not aid an act. Claude also rewrote E097, E119 and E124, which named people A, X, Y or Z although the prompt forbids A, B and Z, and E108, which asked its question before giving the facts.

Claude then checked all 210 rows against the text of their sections and set every status: 155 edit, 55 keep, none dropped. A row is marked edit when its question, answer, key points or gold differ from what 005b drafted (for the M rows, from the v2 copy), and its note says what changed. That pass:

- rewrote 49 drafted questions and 16 template questions. They include the 17 that ran past 40 words and the 13 that copied eight or more consecutive words from the Act, which made them easier for RAG to look up (E031 and E041 did both). Scenarios that named people with letters, reused the section's own illustration or left out a fact the offence needs got new facts;
- fixed 53 reference answers. Some were wrong on the law: E134 said temporary employment takes property out of a person's possession, the opposite of the Explanation to S.3(3); E145 said any foreign citizen can be tried for acts abroad, but S.1(5) reaches foreigners only on Indian ships or aircraft or for attacks on computers in India; E111 called recruiting and arming followers waging war, which S.149 treats as preparing to wage it; E012 made the public servant the one bound to produce the document; E014 gave S.160's fine as an alternative to prison when it is added to it;
- rewrote the key points on 122 rows so that each lists one to three things a correct answer must say. Scenario key points that repeated facts from the question now list the legal elements, rows with four to seven points were cut to three, and the 35 template rows got key points for the first time.

005c froze all 210 rows into `eval.jsonl` (SHA-256 `8a7230a8…`): 20 section lookup, 27 reverse lookup, 33 punishment, 28 definition, 40 scenario, 26 exception, 21 IPC confusion and 15 unanswerable. `.gitattributes` turns off line-ending conversion for the frozen files, because with `core.autocrlf` on, a Windows checkout would rewrite them with CRLF and `--verify` would fail. E127 tests the Exception in S.137(1) and E135 follows clause (b) of S.5's Explanation, while `source_text` holds a different part of the same section; their notes say so. The statuses come from Claude's review, not a person's.

#### The second eval set (v2), replaced

`data/eval/v2/` holds the current plan and the review sheet from its first drafting run. The drafts came back with no blank rows, a gold on every row that matches its label, and a reference answer that cites its gold. The sheet has 137 rows marked keep and 73 marked edit: 43 automatic fixes and the 30 M rows, which Claude wrote from the BNS text and marked "review before keeping". 59 questions named their own section: 18 of 25 punishment, 21 of 25 definition and all 20 exception drafts (v1 had 2, 8 and 15). They were drafted before 005b forbade section numbers in questions. The plan was redrafted with the checks in 005b instead of fixing them by hand, and that redraft is v3. The repo has no server log from the v2 run.

#### The first eval set (v1), retired

`data/eval/v1/` holds the first eval set: the plan it was drafted from, its review sheet (`review_v1.csv`), and the frozen `eval.jsonl` (210 items) with its hash, which `--verify` still accepts. It was retired before any baseline ran because of a bug in the punishment rule. The rule read `max_term` and `min_term` from the top level of a fact's punishment, but step 4 stores them per case, so only life or death penalties qualified: 78 eligible facts instead of 398, and all 25 punishment questions were about life or death. Fixing the rules changed most of the plan. 67 of the 180 items are in both plans, and 19 of the 25 punishment items are now term-only.

The v1 drafts were made in the [Kaggle notebook](https://www.kaggle.com/code/shreeyanshdas/qwen-3-5-4b-instruct). [data/eval/v1/vllm.log](data/eval/v1/vllm.log) is the server log from that run, on vLLM 0.35.0. The weights ship in bf16 and were cast to fp16 for the T4s. Each GPU held 6.76 GiB of weights, which left room for 89,088 tokens of KV cache. The server answered 154 chat requests, all with HTTP 200, and the drafting took about 64 minutes. 005b sent one request at a time then, so generation ran at 16–22 tokens/s while the cache could have held about ten full-length requests at once.

No v1 row was dropped in review: 132 were kept and 78 edited. 32 of the edits added a missing section citation to the reference answer, and 12 corrected the gold section. Three scenario drafts failed (E099, E102, E106), and the 30 manual rows were written by Claude from the BNS text rather than by hand. All 33 still carry the note "review before keeping". `data/eval/v1/retry/` holds a second try at five scenario items with the old script: E099, E102 and E106 failed again, and E124's question in `review_v1.csv` comes from it.

### Step 6 — run the baselines

`006b_run_baseline.py` has a model answer the 210 eval questions, and `005d_metrics.py` scores the answers. The baselines are the untuned student, Qwen3.5 4B, answering from memory (`results/base.jsonl`) and with retrieved BNS sections. The first RAG run searched chunks (`results/base_rag.jsonl`); the default now searches facts (`results/base_rag_facts.jsonl`), the method `006a_retrieval_eval.py` found best ([below](#comparing-retrieval-methods-006a)). The fine-tuned setups in step 10 go through the same scripts: 005d scores any file with one `{"id": "E001", "answer": "..."}` per line.

On Kaggle, serve the student on the first GPU, which leaves the second free for the retrieval model, and have it answer:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.5-4B --dtype half --max-model-len 8192 \
    --gpu-memory-utilization 0.9
export LLM_BASE=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen3.5-4B
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base.jsonl --limit 5
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base.jsonl
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base_rag_facts.jsonl --rag
```

`--limit 5` answers the first five questions as a test, and the full run then carries on from them. Each question goes to the model with a system prompt that asks for one to three sentences, a citation written as "Section <number>(<sub-section>) of the BNS", and a plain statement when the BNS doesn't cover the question. The format is described rather than shown with a real number, because small models copy example numbers. Thinking is off, temperature is 0, answers are capped at 400 tokens, and requests go out eight at a time.

Each answer is written to the output file as it arrives, with the question ID and the model's name, so a stopped session loses nothing. Rerunning the same command resumes: answered questions are kept, and failed ones (and a half-written last line) are tried again. The script stops if the file holds answers from a different model, answers written with `--rag` when this run is without it (or the other way round), or answers from the other retriever. Rows from the first RAG run have no `retriever` field and count as chunks.

With `--rag` the 358 sections become 392 chunks: one per section, with long sections split at line breaks into parts of about 2,500 characters (S.2 alone is 12,700). With `RETRIEVER=facts`, the default, bge-m3 searches the 1,316 facts from step 4, each prefixed with its section number and title. A section ranks by its best-matching fact, and for each of the top 8 sections the model gets the chunk that holds that fact, so a question about one of S.2's definitions gets the part of S.2 with that definition in it. `RETRIEVER=chunks` searches the chunks directly and gives the model the 8 closest, as the first RAG run did. 006a measured facts ahead of chunks with bge-m3: 93.7% recall at 8 against 90.3%. Either way the model is told to answer only from the text it gets.

A question that names a BNS section, as all 20 section lookups do, gets that section first, because embedding models match numbers poorly. IPC sections and sections the BNS doesn't have, such as 420, don't count. Before answering, the script prints how often the gold section was among the retrieved text, per category, since RAG can't answer from a section it never sees. In the first Kaggle run (chunks, bge-m3) that was 91.3% of the 195 answerable questions: 75% for scenarios, 88% for exceptions, 91% for punishments, 96% for definitions, and 100% for section lookups, reverse lookups and IPC confusion. With TF-IDF in place of bge-m3, chunks get 86.7% and facts 85.6%. Each RAG row also lists the chunks it was given and the retriever, and 005d reads the chunk list (see below).

| Variable | Default | What it does |
|---|---|---|
| `LLM_BASE`, `LLM_MODEL` | Ollama, `qwen3.5:4b` | the server and model that answer |
| `WORKERS` | 8 | parallel requests; use 1 for Ollama on the laptop |
| `THINKING=1` | off | leaves Qwen3.5's thinking on and raises `MAX_TOKENS` to 4096. vLLM's `--max-model-len` must hold the prompt plus that. |
| `MAX_TOKENS` | 400 | answer length limit |
| `RETRIEVER` | `facts` | `facts` searches the facts and gives one chunk per top section; `chunks` searches the chunks |
| `FACTS` | `facts.jsonl` next to `sections.jsonl` | the facts file for `RETRIEVER=facts` |
| `EMBED_MODEL` | `BAAI/bge-m3` | retrieval model for `--rag`, which needs `sentence-transformers`. `tfidf` needs no GPU or model download, only scikit-learn, which the project doesn't install: `uv run --with scikit-learn python scripts/006b_run_baseline.py ...` |
| `EMBED_DEVICE` | a GPU with 3 GB free, else CPU | with vLLM on the first GPU as above, the embedder gets the second |
| `TOP_K` | 8 | sections (`facts`) or chunks (`chunks`) per question; a prompt is about 1,100 tokens typically and 5,000 at most |

Then score the runs. The judge is Gemma 4 12B, which is about 24 GB in fp16 and needs both T4s, so stop the Qwen server first:

```bash
vllm serve google/gemma-4-12B-it --dtype half --max-model-len 8192 \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.9
export JUDGE_BASE=http://localhost:8000/v1 JUDGE_MODEL=google/gemma-4-12B-it
python scripts/005c_eval_freeze.py --verify data/eval/v3/eval.jsonl
python scripts/005d_metrics.py data/eval/v3/eval.jsonl --judgecheck
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base.jsonl --judge
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base_rag.jsonl --judge
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base_rag_facts.jsonl --judge
```

Without `--judge`, 005d gives only the rule-based columns and needs no server, so it also runs on the laptop.

#### How 005d_metrics.py scores an answer

005d prints one row per category, plus ALL:

| Column | Question it answers |
|---|---|
| sect hit | Did it cite the right BNS section? |
| clean | The right section, with no wrong ones guessed alongside? |
| exact | The right sub-section too, e.g. 303(2) and not just 303? |
| refusal | On the 15 unanswerable questions, did it say "not covered" without inventing a section? |
| judge | How well did it answer, graded by the judge model? The average of correct = 1, partial = 0.5, wrong and hallucinated = 0 |
| halluc | What share of answers did the judge mark hallucinated? |

The first three columns cover 175 questions: the 195 answerable ones minus the 20 section lookups, which name their section in the question, so citing it proves nothing. Section lookups get `-` there and are left out of ALL. Refusal covers the 15 unanswerable questions, and the judge grades all 210, section lookups included.

The rule-based columns come from the section numbers an answer cites. A citation is "Section 303(2)", "Sec. 303" or "S. 303", with or without sub-sections. Sections of the IPC or of another law don't count: "Section 302 (murder) of the IPC", "Sections 299-302 of the IPC", "IPC Section 476", "Section 138 of the Negotiable Instruments Act", "Section 173 of the BNSS". A hit compares section numbers only, so 303(1) is a hit for 303(2) but not exact; when the gold has no sub-section, exact is the same as sect hit. clean fails when the answer also cites a BNS section that neither the gold nor the reference answer names. A refusal has to match one of the script's "not covered" phrasings ("not covered by the BNS", "there is no such section", "only 358 sections", "under the Motor Vehicles Act" and others). It also loses credit if it cites a BNS section that the reference doesn't name, unless that section was in the text retrieved for the question. A RAG answer often lists what it was given ("the text only has Sections 1, 2 and 197"), and that is not a guess. A closed-book answer was given nothing, so "not in the BNS, though cheating is Section 415" fails: 415 is the IPC's number. A refusal also fails if it claims a BNS section applies, retrieved or not: "but Section 318 applies", "may attract Section 318", "could be charged under Section 318", "under Section 318, cheating is punishable", "Section 318 punishes such conduct". Describing a listed section ("Section 316, which punishes criminal breach of trust") is not a claim, a section reference after the claim doesn't count ("punishable under the SEBI Act, not Section 318"), and sections the reference names are exempt, because E169's reference itself says IPC 420 is now Section 318. The claim check is a list of phrasings, so a claim worded another way gets through; the judge's `hallucinated` label is the check for those. In the baselines, the closed-book run refused 3 of 15 and the RAG run 15 of 15; five closed-book answers matched a "not covered" phrasing but also cited wrong sections as the BNS's (IPC numbers in three, a law that doesn't exist in one), and the scored file lists those sections under `invented`.

The judge sees the question, the reference answer, the key points and the answer, and returns a label and a one-line reason as JSON. The script asks the server to hold the reply to a JSON schema; on a server without structured output, such as vLLM on TPU, set `JUDGE_SCHEMA=0` and the script takes the first JSON object with a label from the reply, skipping any thinking text before it and any code fence around it. correct means the same legal substance and the right section. partial means a key point is missing or the sub-section is wrong. hallucinated means the answer invents a section, punishment, definition or rule, or answers confidently when the BNS doesn't cover the question. Thinking is off (`JUDGE_THINKING=1` turns it on). `JUDGE_MODEL` is required, and the script warns when it is the model that wrote the answers, because a model grading itself is lenient with its own mistakes. When the judge gives no valid grade, after three tries or because the server can't be reached, the answer is left out of the judge columns and listed under the table. Compare models only when that list is empty.

Check the judge before trusting it. `--judgecheck` builds 53 answers whose grade is known from the answer key: 18 reference answers (correct), the same 18 with the section number changed (wrong or hallucinated), 5 with the prison term changed, and for 6 unanswerable questions an honest refusal (correct) and an invented Section 318 (hallucinated or wrong). Use the judge if it agrees on 90% or more. `--selftest` checks the rule-based columns: the reference answers score 100% on every one and empty answers 0%.

Each scoring run writes a `.scored.jsonl` next to the answers (`results/base.scored.jsonl`) with one row per question: the columns above, the sections cited, the guessed sections (`stray`), for unanswerable questions the guessed sections that weren't retrieved (`invented`) and the sections claimed to apply (`claims_section`), `false_refusal` (said "not covered" on an answerable question and missed the section), and the judge's label and reason. A question with no answer in the file is scored as an empty answer.

#### Comparing retrieval methods (006a)

`006a_retrieval_eval.py` measures how well each retrieval method finds the gold section, with no LLM involved, before any of them is built into 006b. On Kaggle with bge-m3 it found facts ahead of chunks at recall@8, 93.7% against 90.3%, so 006b now searches facts by default.

```bash
python scripts/006a_retrieval_eval.py data/eval/v3/eval.jsonl data/interim/sections.jsonl data/interim/facts.jsonl
python scripts/006a_retrieval_eval.py data/eval/v3/eval.jsonl data/interim/sections.jsonl data/interim/facts.jsonl --hyde
```

| Method | How it ranks sections |
|---|---|
| dense-chunks | bge-m3 over the 392 chunks, as 006b `--rag` does with `RETRIEVER=chunks` |
| dense-facts | bge-m3 over the 1,316 facts from step 4, each prefixed with its section and title; a section scores as its best fact. 006b's default. |
| bm25 | keyword search over the chunks |
| hybrid | reciprocal rank fusion of the three above |
| hybrid+rerank | bge-reranker-v2-m3 re-orders hybrid's top 30, reading each section's best chunk |
| +hyde | with `--hyde`, an LLM first rewrites each question as the statute text that would answer it, and that rewrite is searched too |

Every method puts a section the question names first, using 005d's citation parser as 006b does. The script prints recall at 1, 3, 5 and 8 over the 175 questions that aren't section lookups (those are always found, since they are pinned), with scenarios separately, then recall at 8 per category. `results/retrieval_eval.json` has each question's rank of its gold section under each method. Recall here counts sections. With `RETRIEVER=facts` 006b gives one chunk per section, so its printed figure matches dense-facts once the 20 section lookups are added back: with TF-IDF, 84.0% of 175 here is 85.6% of 195 there. With `RETRIEVER=chunks` a long section's parts can take several of the 8 slots, so 006b's figure can be a little lower than dense-chunks.

`--hyde` needs `LLM_BASE` and `LLM_MODEL`. The first rewrite is sent alone, so a server that isn't up stops the run straight away; later failed rewrites fall back to the question. Both models (bge-m3 and the reranker) go on a GPU with 3 GB free, else the CPU, where the reranker is slow. A vLLM server started with `--gpu-memory-utilization 0.9` leaves no GPU that free, so for `--hyde` start it lower, such as 0.6. `EMBED_MODEL=tfidf RERANK_MODEL=none` is a dry run with no GPU; with it, hybrid found the gold section in the top 8 for 86.3% of the 175 questions.

## Models

These picks may change until the experiment is complete.

| Role | Pick | Where it runs |
|---|---|---|
| **Prompt debugging** | [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) ([`qwen3.5:4b`](https://ollama.com/library/qwen3.5) in Ollama) | Laptop, Ollama |
| **Generator** (fact splitting, Q&A) | A Qwen ~27B instruct in 4-bit AWQ/GPTQ, such as [Qwen3.5-27B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | Kaggle, vLLM on both T4s |
| **Student** (the model being fine-tuned) | [Qwen3.5 4B instruct](https://huggingface.co/Qwen/Qwen3.5-4B) | Kaggle, Unsloth |
| **Eval drafting** (eval Q&A pairs, [step 5](#step-5--plan-draft-and-freeze-the-eval-set)) | [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), fp16 | Kaggle, vLLM on both T4s |
| **Judge** | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | Kaggle, vLLM |
| **Embeddings** (RAG, dedup, leak check) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | Kaggle or laptop |

The judge and the eval drafter come from different families than the Qwen generator. Test the judge on about 20 items in fp16 before relying on it.

## Evaluation

The eval set has 210 questions across all 20 chapters, each checked against the text of its section, frozen with a SHA-256 hash before any baseline runs.

| Category | Example |
|---|---|
| Section lookup | What does Section 318 cover? |
| Reverse lookup | Which section punishes snatching? |
| Punishment | Maximum term for theft under 303(2)? |
| Definition / ingredients | What must be proven for cheating? |
| Scenario | A takes B's phone from a table… which offence? |
| Exception / explanation | When is causing death not murder? |
| IPC → BNS confusion | Is murder still punished under Section 302? |
| Unanswerable | What is the BNS penalty for insider trading? |

`005d_metrics.py` scores whether an answer cites the right section (hit, clean and exact), whether it refuses the unanswerable questions, and an LLM judge's grade (correct / partial / wrong / hallucinated); [step 6](#step-6--run-the-baselines) explains each column. Recall per fact is not scored yet.

### Results

| Setup | Section match | Judge: correct | Hallucinated | Refusal accuracy |
|---|---|---|---|---|
| Base | | | | |
| Base + RAG | | | | |
| Fine-tuned | | | | |
| Fine-tuned + RAG | | | | |
| RAFT + RAG | | | | |

## Training defaults (step 9)

QLoRA, 4-bit base, LoRA r=16 / alpha 16 on all linear layers (q, k, v, o, gate, up, down). Train on responses only, 2 epochs, learning rate 2e-4, cosine schedule, 5% warmup, effective batch 16, max sequence length 2048, fp16, gradient checkpointing. Stop or cut epochs if val loss rises while train loss falls.

## Moving to technical manuals

The same steps apply. Expect harder parsing (tables, figures, warnings, step lists), new fact types (procedures, specs with units, part numbers), and version tags on every fact (document, revision, model).