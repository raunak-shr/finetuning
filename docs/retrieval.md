# Comparing retrieval methods (006a)

`006a_retrieval_eval.py` measures how well each retrieval method finds the gold section, with no LLM involved, before any of them is built into [006b](baselines.md). On Kaggle with bge-m3 it found facts ahead of chunks, so 006b searches facts by default.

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

Every method puts a section the question names first, using 005d's citation parser as 006b does. The script prints recall at 1, 3, 5 and 8 over the 175 questions that aren't section lookups (those are always found, since they are pinned), with scenarios separately, then recall at 8 per category. `results/retrieval_eval.json` has each question's rank of its gold section under each method.

## Results

`results/retrieval_eval.json` is the Kaggle run with bge-m3 and the reranker, without `--hyde`. Recall over the 175 questions:

| Method | @1 | @3 | @5 | @8 | scenarios @8 |
|---|---|---|---|---|---|
| dense-chunks | 69.1% | 84.6% | 88.6% | 90.3% | 75.0% |
| dense-facts | 77.7% | 86.3% | 89.7% | 93.7% | 82.5% |
| bm25 | 56.0% | 71.4% | 78.9% | 82.9% | 50.0% |
| hybrid | 70.9% | 83.4% | 89.7% | 93.1% | 75.0% |
| hybrid+rerank | 77.7% | 87.4% | 90.3% | 93.7% | 82.5% |

dense-facts and hybrid+rerank tie at 1 and at 8, and dense-facts needs no reranker, so 006b uses it. Facts beat chunks most on scenarios (82.5% against 75.0%), the category where run 1's retrieval did worst.

Recall here counts sections. With `RETRIEVER=facts` 006b gives one chunk per section, so its printed figure matches dense-facts once the 20 section lookups are added back: 93.7% of 175 here is 94.4% of 195 there, and run 2's retrieved lists hold the gold section for 94.4% of the 195. With `RETRIEVER=chunks` a long section's parts can take several of the 8 slots, so 006b's figure can be a little lower than dense-chunks.

## Settings

`--hyde` needs `LLM_BASE` and `LLM_MODEL`. The first rewrite is sent alone, so a server that isn't up stops the run straight away; later failed rewrites fall back to the question. Both models (bge-m3 and the reranker) go on a GPU with 3 GB free, else the CPU, where the reranker is slow. A vLLM server started with `--gpu-memory-utilization 0.9` leaves no GPU that free, so for `--hyde` start it lower, such as 0.6. `RERANK_POOL` sets how many of hybrid's sections the reranker reads (30). `EMBED_MODEL=tfidf RERANK_MODEL=none` is a dry run with no GPU; with it, hybrid found the gold section in the top 8 for 86.3% of the 175 questions.
