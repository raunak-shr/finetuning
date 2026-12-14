# Building the eval set (step 5)

The commands are in the [README](../README.md#step-5--plan-draft-and-freeze-the-eval-set). The current set is `data/eval/v3/eval.jsonl`; v1 and v2, described at the end, were replaced before any baseline ran.

## Choosing the items (005a)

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

## Drafting the questions (005b)

`005b_eval_draft.py` sends each of the 145 facts, with the full text of its section, to **Mistral-7B-Instruct-v0.3** (`mistralai/Mistral-7B-Instruct-v0.3`) and gets back JSON with a question, a reference answer of 1–3 sentences, and 1–3 key points a correct answer must contain. Mistral is a different family from the Qwen model that will generate the training data, so the test questions aren't written in the training data's style. Requests go out eight at a time (set `WORKERS` to change it) so vLLM can batch them; the rows still come out in plan order. The gold section doesn't come from the model. The script reads it from the fact's label (in S.303, `(2)` and `(2)Proviso` give 303(2); a label with no subsection, such as `main` or `Expl`, gives just the section number, and so does every section lookup), and the prompt tells the model to cite exactly that, as in "Section 303(2) of the BNS". Missing citations and wrong gold sections were the two fixes the v1 review made most often. Once the model knows the section, it tends to put it in the question too, so every prompt except section lookup forbids section numbers in the question.

Each fact gets up to four tries, with temperature going from 0.4 to 0.85 and output capped at 700 tokens. A try is wasted when the JSON doesn't parse (small models sometimes loop on whitespace inside it) or when the draft fails one of these checks:

- the question names a section, in any category except section lookup;
- the reference answer doesn't cite the gold section;
- the answer is under 60 characters, or the question over 300;
- the answer gives a prison term or fine that the section doesn't. Amounts are compared as numbers, so "5,000 rupees", "Rs. 5,000" and "five thousand rupees" match, and "18 years" matches "eighteen years".

The first draft that passes is kept. If none does, the script keeps the one with the fewest problems. A missing citation doesn't count as one, because the script can add it: when the kept draft doesn't cite its gold, it appends "(Section 303(2) of the BNS.)". Anything still wrong goes in the row's `notes` after "FIX:", and the script lists those rows when it finishes.

The README's Kaggle command serves Mistral on both T4s with `--max-model-len 8192`, which gives 89,088 tokens of KV cache. The longest prompt in the plan is about 2,100 tokens, and a draft adds at most 700, so 32 requests fit at once (`WORKERS=32`). Run a handful of items first: if the server rejects the JSON schema, every row comes back "FIX: draft failed".

## Reviewing and freezing (005c)

The review sheet has 210 rows: the 180 planned items plus 30 rows (`M001`–`M030`) for questions written by hand. The M rows are empty unless `MANUAL_ROWS` names an earlier review sheet; then its M rows are copied over with a blank status, so 005c leaves them out until someone reviews them. Every status in a new sheet is blank, so writing it over a reviewed sheet throws that review away. `source_text` holds the fact each question was drafted from, to check the reference answer against. The 35 template rows come without key points; add them during review. Every row needs a `status` of keep, edit or drop before the set is frozen.

`005c_eval_freeze.py` keeps the rows marked keep or edit and writes nothing if any of them fails a check: an unknown category, an empty question or answer, a missing gold section, a gold that isn't a BNS section like 303 or 303(2), an unanswerable item with a gold section, a question that names a section number (allowed only in section lookups, and in IPC-confusion and unanswerable questions, which name an IPC or nonexistent section on purpose), or a duplicate question. It saves the SHA-256 of `eval.jsonl` to `eval.sha256`. Once the baselines (step 6) have run, the file must not change; `--verify` checks it before every scoring run.

## Files in each eval folder

Each folder under `data/eval/` uses the same file names:

| File | What it is | v1 | v2 | v3 |
|---|---|---|---|---|
| `plan.jsonl` | the 180 items 005a picked | yes | yes | yes, a copy of v2's |
| `review_before_fill.csv` | the review sheet exactly as 005b wrote it | yes | no | yes |
| `review_v1.csv` … `review_v3.csv` | the same sheet with the review's edits | yes | yes | yes |
| `eval.jsonl`, `eval.sha256` | the frozen set and its hash | yes | no | yes |
| `vllm.log` | the vLLM server log from the drafting run | yes | no | yes |

## The current set (v3)

`data/eval/v3/` has the same plan as v2, redrafted on Kaggle with the checks above and 32 requests at a time. Its `vllm.log` covers a six-item test and the full run: 297 requests, all HTTP 200. The full run took about four minutes, generation ran at 200–300 tokens/s, and 58% of prompt tokens came from the prefix cache. 117 of the 145 drafts passed every check. Of the other 28, 27 named their own section and one question ran to 396 characters, past the 300 limit. Questions naming their section, compared with v2:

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

## The second eval set (v2), replaced

`data/eval/v2/` holds the current plan and the review sheet from its first drafting run. The drafts came back with no blank rows, a gold on every row that matches its label, and a reference answer that cites its gold. The sheet has 137 rows marked keep and 73 marked edit: 43 automatic fixes and the 30 M rows, which Claude wrote from the BNS text and marked "review before keeping". 59 questions named their own section: 18 of 25 punishment, 21 of 25 definition and all 20 exception drafts (v1 had 2, 8 and 15). They were drafted before 005b forbade section numbers in questions. The plan was redrafted with the checks in 005b instead of fixing them by hand, and that redraft is v3. The repo has no server log from the v2 run.

## The first eval set (v1), retired

`data/eval/v1/` holds the first eval set: the plan it was drafted from, its review sheet (`review_v1.csv`), and the frozen `eval.jsonl` (210 items) with its hash, which `--verify` still accepts. It was retired before any baseline ran because of a bug in the punishment rule. The rule read `max_term` and `min_term` from the top level of a fact's punishment, but step 4 stores them per case, so only life or death penalties qualified: 78 eligible facts instead of 398, and all 25 punishment questions were about life or death. Fixing the rules changed most of the plan. 67 of the 180 items are in both plans, and 19 of the 25 punishment items are now term-only.

The v1 drafts were made in the [Kaggle notebook](https://www.kaggle.com/code/shreeyanshdas/qwen-3-5-4b-instruct). [data/eval/v1/vllm.log](../data/eval/v1/vllm.log) is the server log from that run, on vLLM 0.35.0. The weights ship in bf16 and were cast to fp16 for the T4s. Each GPU held 6.76 GiB of weights, which left room for 89,088 tokens of KV cache. The server answered 154 chat requests, all with HTTP 200, and the drafting took about 64 minutes. 005b sent one request at a time then, so generation ran at 16–22 tokens/s while the cache could have held about ten full-length requests at once.

No v1 row was dropped in review: 132 were kept and 78 edited. 32 of the edits added a missing section citation to the reference answer, and 12 corrected the gold section. Three scenario drafts failed (E099, E102, E106), and the 30 manual rows were written by Claude from the BNS text rather than by hand. All 33 still carry the note "review before keeping". `data/eval/v1/retry/` holds a second try at five scenario items with the old script: E099, E102 and E106 failed again, and E124's question in `review_v1.csv` comes from it.
