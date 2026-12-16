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
│   │   ├── v1/     # first eval set, retired (see docs/eval-set.md)
│   │   ├── v2/     # first draft of the current plan, replaced by v3 before freezing
│   │   └── v3/     # current eval set, frozen
│   └── train/      # generated, filtered training data
├── docs/           # how each step works, in detail
├── results/        # model outputs and scores per run
│   └── run1_chunks/  # the first baseline run (RAG searching chunks)
├── scripts/        # one script per pipeline step, prefixed with its step number (005a_eval_plan.py)
├── main.py
├── pyproject.toml  # managed with uv
└── uv.lock
```

| Doc | What it covers |
|---|---|
| [docs/parsing.md](docs/parsing.md) | steps 2–4: the PDF quirks the parsers handle, fact labels, punishment cases, the LLM pass |
| [docs/eval-set.md](docs/eval-set.md) | step 5: how items are picked, drafted, checked, reviewed and frozen, and why v1 and v2 were replaced |
| [docs/baselines.md](docs/baselines.md) | step 6: how 006b prompts, resumes and retrieves, its settings, and the results of both runs |
| [docs/scoring.md](docs/scoring.md) | what each column of `005d_metrics.py` measures, the judge, and the scored file |
| [docs/retrieval.md](docs/retrieval.md) | 006a's comparison of retrieval methods |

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
| 6 | Baselines (base, base + RAG) | Kaggle | `scripts/006a_retrieval_eval.py`, `006b_run_baseline.py`, scored by `005d_metrics.py` | `results/retrieval_eval.json`, `results/base.jsonl`, `results/base_rag.jsonl`, a `.scored.jsonl` for each | Two runs answered and rule-scored (run 1 in `results/run1_chunks/`); judge not run yet |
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

One record per section, with its title, chapter, sub-heading, text, and flags for illustrations, explanations and exceptions. [docs/parsing.md](docs/parsing.md#step-2--parse-the-bns) lists the quirks in this copy of the PDF that the script works around.

### Step 3 — parse the IPC mapping

```powershell
python scripts/003_parse_mapping.py "data\raw\COMPARISON SUMMARY BNS to IPC.pdf" data/interim/bns_ipc_map.jsonl
# 533 rows | BNS sections covered: 358/358 | missing: []
```

One record per table row, kept at subsection level (`103 (1)` → IPC 302), with rows that have no IPC equivalent marked `is_new`.

### Step 4 — build the fact inventory

```powershell
python scripts/004_build_facts.py data/interim/sections.jsonl data/interim/facts.jsonl
# 1316 facts from 358 sections | lowest section coverage: 100.0%
```

Each fact is a verbatim unit (subsection, clause, explanation, illustration, exception or proviso) with an ID such as `S303-F4`, a label for its place in the section, tags, and punishment details split into cases. The script fails if any fact isn't verbatim. `--llm` splits long units with an LLM, though for this Act it has nothing worth doing; [docs/parsing.md](docs/parsing.md#step-4--build-the-fact-inventory) explains the labels, the punishment cases and the LLM pass.

### Step 5 — plan, draft and freeze the eval set

```powershell
python scripts/005a_eval_plan.py data/interim/facts.jsonl data/interim/bns_ipc_map.jsonl data/eval/v3/plan.jsonl
```

Draft on Kaggle (2×T4):

```bash
vllm serve mistralai/Mistral-7B-Instruct-v0.3 --dtype half --max-model-len 8192 \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.9
LLM_BASE=http://localhost:8000/v1 LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.3 WORKERS=32 \
MANUAL_ROWS=data/eval/v2/review_v2.csv \
    python scripts/005b_eval_draft.py data/eval/v3/plan.jsonl data/interim/sections.jsonl data/eval/v3/review_v3.csv
```

Review the sheet (every row needs a `status` of keep, edit or drop), then freeze it:

```powershell
python scripts/005c_eval_freeze.py data/eval/v3/review_v3.csv data/eval/v3/eval.jsonl
python scripts/005c_eval_freeze.py --verify data/eval/v3/eval.jsonl   # before every scoring run
```

005a picks 180 items: 145 facts for questions and 35 from templates (IPC confusion and unanswerable). 005b has Mistral-7B draft a question, a reference answer and key points for each fact, with the gold section read from the fact's label. 005c checks the reviewed rows and saves the frozen set's SHA-256. The frozen `data/eval/v3/eval.jsonl` has 210 items: 20 section lookup, 27 reverse lookup, 33 punishment, 28 definition, 40 scenario, 26 exception, 21 IPC confusion and 15 unanswerable. [docs/eval-set.md](docs/eval-set.md) has the details.

### Step 6 — run the baselines

Compare retrieval methods first, with no LLM ([docs/retrieval.md](docs/retrieval.md)):

```bash
python scripts/006a_retrieval_eval.py data/eval/v3/eval.jsonl data/interim/sections.jsonl data/interim/facts.jsonl
```

Serve the student on the first GPU, which leaves the second free for the retrieval model, and have it answer from memory and with RAG:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.5-4B --dtype half --max-model-len 8192 \
    --gpu-memory-utilization 0.9
export LLM_BASE=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen3.5-4B
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base.jsonl --limit 5
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base.jsonl
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base_rag.jsonl --rag
```

Then score the runs. The judge is Mistral-Small-24B-Instruct-2501 in 4-bit AWQ, about 14 GB across both T4s, so stop the Qwen server first:

```bash
vllm serve stelterlab/Mistral-Small-24B-Instruct-2501-AWQ --served-model-name judge --port 8001 \
    --quantization awq --dtype half --tensor-parallel-size 2 --max-model-len 4096 --gpu-memory-utilization 0.9
export JUDGE_BASE=http://localhost:8001/v1 JUDGE_MODEL=judge
python scripts/005c_eval_freeze.py --verify data/eval/v3/eval.jsonl
python scripts/005d_metrics.py data/eval/v3/eval.jsonl --judgecheck
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base.jsonl --judge
python scripts/005d_metrics.py data/eval/v3/eval.jsonl results/base_rag.jsonl --judge
```

`--limit 5` answers five questions as a test, and rerunning a command resumes where it stopped. With `--rag`, 006b searches the step 4 facts with bge-m3 and gives the model the text of the 8 best sections; `RETRIEVER=chunks` searches chunks of the sections instead, as run 1 did. 005d writes a `.scored.jsonl` next to each answers file. Without `--judge` it gives only the rule-based columns and needs no server, so it also runs on the laptop. Use the judge only if `--judgecheck` agrees with the answer key on 90% or more. On a server without structured output, such as vLLM on TPU, add `JUDGE_SCHEMA=0`.

[docs/baselines.md](docs/baselines.md) covers 006b's prompt, resuming, retrieval and settings, and [docs/scoring.md](docs/scoring.md) what each of 005d's columns measures.

## Models

These picks may change until the experiment is complete.

| Role | Pick | Where it runs |
|---|---|---|
| **Prompt debugging** | [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) ([`qwen3.5:4b`](https://ollama.com/library/qwen3.5) in Ollama) | Laptop, Ollama |
| **Generator** (fact splitting, Q&A) | A Qwen ~27B instruct in 4-bit AWQ/GPTQ, such as [Qwen3.5-27B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | Kaggle, vLLM on both T4s |
| **Student** (the model being fine-tuned) | [Qwen3.5 4B instruct](https://huggingface.co/Qwen/Qwen3.5-4B) | Kaggle, Unsloth |
| **Eval drafting** (eval Q&A pairs, [step 5](#step-5--plan-draft-and-freeze-the-eval-set)) | [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), fp16 | Kaggle, vLLM on both T4s |
| **Judge** | [Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501), 4-bit AWQ ([stelterlab/Mistral-Small-24B-Instruct-2501-AWQ](https://huggingface.co/stelterlab/Mistral-Small-24B-Instruct-2501-AWQ)) | Kaggle, vLLM on both T4s |
| **Embeddings** (RAG, dedup, leak check) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | Kaggle or laptop |

The judge and the eval drafter come from different families than the Qwen generator and student. Gemma 3 and 4 don't work on T4s: Gemma 4's kernels need more shared memory than a T4 has, and Gemma 3 breaks in fp16, the only half precision a T4 has. Gemma 3 27B would suit a TPU v5e-8, which runs bf16. The judge passed `--judgecheck` at 92% (54 of 59).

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

`005d_metrics.py` scores whether an answer cites the right section (hit, clean and exact), whether it refuses the unanswerable questions, and an LLM judge's grade (correct / partial / wrong / hallucinated); [docs/scoring.md](docs/scoring.md) explains each column. Recall per fact is not scored yet.

### Results

| Setup | Section match | Judge score | Hallucinated | Refusal accuracy |
|---|---|---|---|---|
| Base | 0.6% | 5.0% | 77.6% | 4 of 15 |
| Base + RAG | 90.9% | 70.5% | 13.8% | 15 of 15 |
| Fine-tuned | | | | |
| Fine-tuned + RAG | | | | |
| RAFT + RAG | | | | |

Section match is 005d's sect hit over the 175 questions that aren't section lookups, from run 2 (`results/base.scored.jsonl`, and `results/base_rag.scored.jsonl` with RAG searching facts). Judge score is the average over all 210 answers of correct = 1, partial = 0.5, wrong and hallucinated = 0; Hallucinated is the share the judge marked hallucinated, which moves with the judge's wording even when the score doesn't, so read it loosely. Run 1, with RAG searching chunks, scored 0.6% and 3 of 15 from memory and 88.0% and 15 of 15 with RAG; [docs/baselines.md](docs/baselines.md#results-so-far) has both runs in full.

## Training defaults (step 9)

QLoRA, 4-bit base, LoRA r=16 / alpha 16 on all linear layers (q, k, v, o, gate, up, down). Train on responses only, 2 epochs, learning rate 2e-4, cosine schedule, 5% warmup, effective batch 16, max sequence length 2048, fp16, gradient checkpointing. Stop or cut epochs if val loss rises while train loss falls.

## Moving to technical manuals

The same steps apply. Expect harder parsing (tables, figures, warnings, step lists), new fact types (procedures, specs with units, part numbers), and version tags on every fact (document, revision, model).
