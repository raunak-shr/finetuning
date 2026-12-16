# Running the baselines (step 6)

The commands are in the [README](../README.md#step-6--run-the-baselines). `006b_run_baseline.py` has a model answer the 210 eval questions, and [`005d_metrics.py`](scoring.md) scores the answers. The baselines are the untuned student, Qwen3.5 4B, answering from memory and with retrieved BNS text. The fine-tuned setups in step 10 go through the same scripts: 005d scores any file with one `{"id": "E001", "answer": "..."}` per line.

| File | Run | Answers |
|---|---|---|
| `results/base.jsonl` | 2 | from memory |
| `results/base_rag.jsonl` | 2 | with RAG, searching facts (`RETRIEVER=facts`, the default) |
| `results/run1_chunks/base.jsonl` | 1 | from memory |
| `results/run1_chunks/base_rag.jsonl` | 1 | with RAG, searching chunks (`RETRIEVER=chunks`) |

Each has a `.scored.jsonl` next to it. Run 1 searched chunks; [006a](retrieval.md) then found facts ahead of chunks, and run 2 used facts.

## How 006b asks

`--limit 5` answers the first five questions as a test, and the full run then carries on from them. Each question goes to the model with a system prompt that asks for one to three sentences, a citation written as "Section <number>(<sub-section>) of the BNS", and a plain statement when the BNS doesn't cover the question. The format is described rather than shown with a real number, because small models copy example numbers. Thinking is off, temperature is 0, answers are capped at 400 tokens, and requests go out eight at a time.

## Resuming

Each answer is written to the output file as it arrives, with the question ID and the model's name, so a stopped session loses nothing. Rerunning the same command resumes: answered questions are kept, and failed ones (and a half-written last line) are tried again. The script stops if the file holds answers from a different model, answers written with `--rag` when this run is without it (or the other way round), or answers from the other retriever. Rows from run 1 have no `retriever` field and count as chunks.

## How RAG retrieves

With `--rag` the 358 sections become 392 chunks: one per section, with long sections split at line breaks into parts of about 2,500 characters (S.2 alone is 12,700). With `RETRIEVER=facts`, the default, bge-m3 searches the 1,316 facts from step 4, each prefixed with its section number and title. A section ranks by its best-matching fact, and for each of the top 8 sections the model gets the chunk that holds that fact, so a question about one of S.2's definitions gets the part of S.2 with that definition in it. `RETRIEVER=chunks` searches the chunks directly and gives the model the 8 closest, as run 1 did. Either way the model is told to answer only from the text it gets.

A question that names a BNS section, as all 20 section lookups do, gets that section first, because embedding models match numbers poorly. IPC sections and sections the BNS doesn't have, such as 420, don't count. Before answering, the script prints how often the gold section was among the retrieved text, per category, since RAG can't answer from a section it never sees. Each RAG row also lists the chunks it was given and the retriever, and 005d reads the chunk list (see [scoring](scoring.md)).

On Kaggle with bge-m3, the gold section was among the retrieved text for this share of the 195 answerable questions:

| Category | Run 1, chunks | Run 2, facts |
|---|---|---|
| Section lookup | 100% | 100% |
| Reverse lookup | 100% | 96% |
| Punishment | 91% | 97% |
| Definition | 96% | 100% |
| Scenario | 75% | 82% |
| Exception | 88% | 92% |
| IPC confusion | 100% | 100% |
| All | 91.3% | 94.4% |

Run 2's 94.4% is what 006a measured for dense-facts over the same 195 questions. With TF-IDF in place of bge-m3, chunks get 86.7% and facts 85.6%.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `LLM_BASE`, `LLM_MODEL` | Ollama, `qwen3.5:4b` | the server and model that answer |
| `WORKERS` | 8 | parallel requests; use 1 for Ollama on the laptop |
| `THINKING=1` | off | leaves Qwen3.5's thinking on and raises `MAX_TOKENS` to 4096. vLLM's `--max-model-len` must hold the prompt plus that. |
| `MAX_TOKENS` | 400 | answer length limit |
| `RETRIEVER` | `facts` | `facts` searches the facts and gives one chunk per top section; `chunks` searches the chunks |
| `FACTS` | `facts.jsonl` next to `sections.jsonl` | the facts file for `RETRIEVER=facts` |
| `EMBED_MODEL` | `BAAI/bge-m3` | retrieval model for `--rag`, which needs `sentence-transformers`. `tfidf` needs no GPU or model download, only scikit-learn, which the project doesn't install: `uv run --with scikit-learn python scripts/006b_run_baseline.py ...` |
| `EMBED_DEVICE` | a GPU with 3 GB free, else CPU | with vLLM on the first GPU as in the README, the embedder gets the second |
| `TOP_K` | 8 | sections (`facts`) or chunks (`chunks`) per question; a prompt is about 1,100 tokens typically and 5,000 at most |

## Results so far

The rule-based columns from 005d, over the 175 questions that aren't section lookups, and refusals on the 15 unanswerable ones. The judge columns (Mistral-Small-24B AWQ, run 2 only) grade all 210 answers.

| Run | Answers | sect hit | clean | exact | refusal |
|---|---|---|---|---|---|
| 1 | from memory | 0.6% | 0.0% | 0.0% | 3 of 15 |
| 1 | RAG, chunks | 88.0% | 76.0% | 80.6% | 15 of 15 |
| 2 | from memory | 0.6% | 0.0% | 0.0% | 4 of 15 |
| 2 | RAG, facts | 90.9% | 77.7% | 81.7% | 15 of 15 |

| Run 2 | judge | halluc | correct | partial | wrong | hallucinated |
|---|---|---|---|---|---|---|
| from memory | 5.0% | 77.6% | 6 | 9 | 32 | 163 |
| RAG, facts | 70.5% | 13.8% | 124 | 48 | 9 | 29 |

With RAG the judge score by category is 57% for definitions, 58% for exceptions, 62.5% for scenarios, 67% for reverse lookups, 74% for IPC confusion, 82.5% for section lookups, 85% for punishments and 93% for unanswerable questions. The model cites the right section on 91% of questions but is fully correct on 59%: with the right text in front of it, it still gets definitions, exceptions and scenarios wrong, which is what fine-tuning and RAFT have to fix. With 21 to 40 questions per category, one or two answers move a category by 3 to 8 points. The hallucinated share depends on the judge's wording: the rubric change for refusals moved the closed-book run from 58% to 78% hallucinated while its score stayed at 5%, because the judge moved answers between wrong and hallucinated, both worth 0.

From memory, the model almost never cites the right BNS section. Temperature is 0, yet 16 of the 210 closed-book answers differ between the two runs.

In run 2, eight closed-book answers to unanswerable questions said the BNS doesn't cover them, and four of those lost the credit for citing sections as the BNS's. E166, E172 and E174 gave IPC numbers (cheating as Section 415 or 420, criminal breach of trust as 406, forgery as 465, rash driving as 279), and E175 said Section 174 of the BNS governs recording an FIR. The scored file lists those sections under `invented`. E173 counts as a refusal although it says copyright is now governed by a "Bharatiya Samanya Niyamika Adhiniyam, 2023", a law that doesn't exist: it cites no section, so only the judge can catch it. Run 1 refused 3 of 15; five of its "not covered" answers cited wrong sections.
