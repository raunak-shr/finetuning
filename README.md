# BNS fine-tuning

A practice project for fine-tuning a small LLM to answer questions about the **Bharatiya Nyaya Sanhita, 2023 (BNS)**, India's criminal code that replaced the Indian Penal Code on 1 July 2024. The pipeline built here (parse → fact inventory → eval set → synthetic Q&A → QLoRA → evaluate against RAG) will later be reused for **technical manuals**.

The main question this project answers: on a closed, structured document, how do **fine-tuning**, **RAG**, and the two **combined** (including RAFT) compare on factual accuracy, citation of the right section, and refusing questions the document doesn't cover?

## Project layout

```
finetuning/
├── data/
│   ├── raw/        # source PDFs (not committed if large)
│   ├── interim/    # parsed sections, IPC mapping, fact inventory
│   ├── eval/       # frozen eval set + metrics
│   └── train/      # generated, filtered training data
├── results/        # model outputs and scores per run
├── scripts/        # one script per pipeline step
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

**Kaggle** (all GPU work): Accelerator **GPU T4 x2**, Internet on, phone-verified account. Add `HF_TOKEN` and `WANDB_API_KEY` under Add-ons → Secrets. T4s have no bf16, so everything runs in **fp16**. Sessions stop at 12 hours, so long jobs write checkpoints and can resume.

## Pipeline

| # | Step | Runs on | Script | Output | Status |
|---|---|---|---|---|---|
| 1 | Setup | Laptop + Kaggle | — | repo, Kaggle Dataset | Done |
| 2 | Parse BNS into sections | Laptop | `scripts/parse_bns.py` | `data/interim/sections.jsonl` | Done |
| 3 | Parse BNS → IPC mapping | Laptop | `scripts/parse_mapping.py` | `data/interim/bns_ipc_map.jsonl` | Script ready |
| 4 | Build fact inventory | Laptop (+ LLM) | `scripts/build_facts.py` | `data/interim/facts.jsonl` | Script ready |
| 5 | Write and freeze eval set | You + Kaggle | — | `data/eval/eval.jsonl`, `metrics.py` | To do |
| 6 | Baselines (base, base + RAG) | Kaggle | — | `results/base*.jsonl` | To do |
| 7 | Generate training Q&A | Laptop (debug) → Kaggle | — | `data/train/raw_qa.jsonl` | To do |
| 8 | Filter, dedupe, fill gaps | Kaggle | — | `data/train/train.jsonl`, `val.jsonl` | To do |
| 9 | QLoRA training | Kaggle | — | LoRA adapter | To do |
| 10 | Evaluate 4 setups | Kaggle | — | `results/` + error log | To do |
| 11 | RAFT | Kaggle | — | RAFT adapter | To do |
| 12 | Export (GGUF → Ollama) | Kaggle → Laptop | — | `bns-4b.gguf` | To do |

The eval set (step 5) is written **before** any training data exists, so nothing in training can leak into the test.

### Step 2 — parse the BNS

```powershell
python scripts/parse_bns.py "data\raw\BNS- ENG_compressed.pdf" data/interim/sections.jsonl
# OK: 358 sections, 20 chapters
```

One record per section: `section`, `title`, `chapter`, `chapter_title`, `sub_heading` (e.g. "Of theft"), `text`, and flags for illustrations, explanations and exceptions. The script strips running headers, page numbers and the commencement footnote. It also handles quirks in this copy of the PDF: a footnote marker in S.1, the typo "CHAPTER IIl", headings split one word per line, lines that wrap in the middle of a cross-reference (a line ending "sub-section" and the next starting "(1), whoever…"), which would otherwise be read as a new subsection, and two subsections run onto the end of the previous line (S.144, S.178).

### Step 3 — parse the IPC mapping

```powershell
python scripts/parse_mapping.py "data\raw\COMPARISON SUMMARY BNS to IPC.pdf" data/interim/bns_ipc_map.jsonl
# 533 rows | BNS sections covered: 358/358 | missing: []
```

One record per table row, kept at subsection level (`103 (1)` → IPC 302). The script merges rows split across pages, expands ranges like "230 to 232", and marks rows with no IPC equivalent (`is_new`). The "new" flag is the table's own view: e.g. S.152 is marked new, though it is often compared with IPC 124A.

### Step 4 — build the fact inventory

```powershell
python scripts/build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl
# 1316 facts from 358 sections | lowest section coverage: 100.0%
```

Each fact is a verbatim unit (subsection, clause, explanation, illustration, exception or proviso) with an ID numbered in order within its section (`S303-F4`), a label giving its place in the section's structure, tags (punishment / definition / exception), punishment details, and the lead-in `context` that list items need. Labels follow nesting: `(28)(k)(i)` is item (i) of clause (k) of subsection (28), `(2)Expl(a)` is item (a) of the Explanation to subsection (2), and `Exc1Ill(a)` is illustration (a) of Exception 1. A unit split into pieces gets `#1`, `#2`… (`Expl2#3`), and each piece after the first carries the text before it as `context`. The script fails if any fact isn't verbatim, and reports coverage per section.

Punishment details are split into cases, because one provision often sets different penalties for different situations. S.303(2) has two: up to three years for theft, and one to five years on a second or subsequent conviction. Each case has its verbatim `text` and `death`, `life`, `community_service`, `min_term`, `max_term`, `min_fine` and `max_fine`, read only from the penalty itself. "Abets an offence punishable with death" doesn't set `death`, because that death penalty belongs to the other offence. Illustrations get no punishment details.

Add `--llm` to split the 32 units longer than 600 characters into atomic facts using any OpenAI-compatible server (vLLM on Kaggle, or Ollama locally for prompt debugging). A split is kept only if every piece is verbatim, the pieces come in order without overlapping, each has at least five words and ends at `.`, `;` or `:` (or at the end of the unit), and together they cover at least 98% of the unit. Otherwise the unit stays whole.

In practice the LLM pass has nothing worth doing for this Act, and the rule pass doesn't need it. Of the 32 units still over 600 characters, 28 are single sentences: cutting one at its commas gives phrases like "Whoever, being a public servant," that aren't facts on their own. The other four (S.55, S.56, S.105, S.339) are already divided into punishment cases. Their sub-structure is left to Q&A generation, which reads the whole unit. The two units that did need splitting, S.87 and S.314 Explanation 2, are split by rule (`RULE_SPLITS` in the script), and S.335's (A)/(B)/(C) structure is parsed directly.

LLM answers are saved to `llm_splits.json` next to the output after every call, so a stopped Kaggle session resumes where it left off. Runs without `--llm` read the same file: copy it to the laptop and `facts.jsonl` rebuilds identically with no GPU. The script turns off thinking for Qwen3-family models, which otherwise spend thousands of tokens reasoning and can return an empty answer. It uses `reasoning_effort` for Ollama (port 11434) and `chat_template_kwargs` for anything else, such as vLLM.

```powershell
$env:LLM_BASE="http://localhost:8000/v1"; $env:LLM_MODEL="<model served by vLLM>"
python scripts/build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl --llm
```

## Models

| Role | Model | Runs on |
|---|---|---|
| Prompt debugging | Qwen3.5 4B (`qwen3.5:4b`) | Laptop, Ollama |
| Generator (fact splitting, Q&A) | Qwen ~27B instruct, AWQ/GPTQ 4-bit | Kaggle, vLLM, tensor-parallel on 2×T4 |
| Student (fine-tuned) | Qwen3.5 4B instruct | Kaggle, Unsloth QLoRA |
| Judge + eval drafting | Gemma 4 12B (different family from the generator) | Kaggle, vLLM |
| Embeddings (RAG, dedup, leak check) | BAAI/bge-m3 | Kaggle or laptop |

Confirm exact Hugging Face IDs before use, and test the judge on about 20 items in fp16 first.

## Evaluation

The eval set has 150–200 hand-reviewed questions across all 20 chapters, frozen with a SHA-256 hash before any baseline runs.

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

The metrics are section-number exact match, an LLM-judge rubric (correct / partial / wrong / hallucinated), refusal accuracy on unanswerable questions, and recall per fact.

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