# How 005d_metrics.py scores an answer

`005d_metrics.py` scores a file of answers against the frozen eval set. The commands are in the [README](../README.md#step-6--run-the-baselines). Without `--judge` it gives only the rule-based columns and needs no server, so it also runs on the laptop.

It prints one row per category, plus ALL:

| Column | Question it answers |
|---|---|
| sect hit | Did it cite the right BNS section? |
| clean | The right section, with no wrong ones guessed alongside? |
| exact | The right sub-section too, e.g. 303(2) and not just 303? |
| refusal | On the 15 unanswerable questions, did it say "not covered" without inventing a section? |
| judge | How well did it answer, graded by the judge model? The average of correct = 1, partial = 0.5, wrong and hallucinated = 0 |
| halluc | What share of answers did the judge mark hallucinated? |

The first three columns cover 175 questions: the 195 answerable ones minus the 20 section lookups, which name their section in the question, so citing it proves nothing. Section lookups get `-` there and are left out of ALL. Refusal covers the 15 unanswerable questions, and the judge grades all 210, section lookups included.

## Citations

The rule-based columns come from the section numbers an answer cites. A citation is "Section 303(2)", "Sec. 303" or "S. 303", with or without sub-sections. Sections of the IPC or of another law don't count: "Section 302 (murder) of the IPC", "Sections 299-302 of the IPC", "IPC Section 476", "Section 138 of the Negotiable Instruments Act", "Section 173 of the BNSS".

A hit compares section numbers only, so 303(1) is a hit for 303(2) but not exact; when the gold has no sub-section, exact is the same as sect hit. clean fails when the answer also cites a BNS section that neither the gold nor the reference answer names.

## Refusals

A refusal has to match one of the script's "not covered" phrasings ("not covered by the BNS", "there is no such section", "only 358 sections", "under the Motor Vehicles Act" and others). It also loses credit if it cites a BNS section that the reference doesn't name, unless that section was in the text retrieved for the question. A RAG answer often lists what it was given ("the text only has Sections 1, 2 and 197"), and that is not a guess. A closed-book answer was given nothing, so "not in the BNS, though cheating is Section 415" fails: 415 is the IPC's number.

A refusal also fails if it claims a BNS section applies, retrieved or not: "but Section 318 applies", "may attract Section 318", "could be charged under Section 318", "under Section 318, cheating is punishable", "Section 318 punishes such conduct". Describing a listed section ("Section 316, which punishes criminal breach of trust") is not a claim, a section reference after the claim doesn't count ("punishable under the SEBI Act, not Section 318"), and sections the reference names are exempt, because E169's reference itself says IPC 420 is now Section 318. The claim check is a list of phrasings, so a claim worded another way gets through, and so does a refusal that invents a law without citing a section; the judge's `hallucinated` label is the check for those. [The baseline results](baselines.md#results-so-far) have examples of both.

## The judge

The judge sees the question, the reference answer, the key points and the answer, and returns a label and a one-line reason as JSON. The script asks the server to hold the reply to a JSON schema; on a server without structured output, such as vLLM on TPU, set `JUDGE_SCHEMA=0` and the script takes the first JSON object with a label from the reply, skipping any thinking text before it and any code fence around it. correct means the same legal substance and the right section. partial means a key point is missing or the sub-section is wrong. hallucinated means the answer invents a section, punishment, definition or rule, or answers confidently when the BNS doesn't cover the question. A refusal that names or describes the sections it was shown, as RAG answers do ("the text only contains sections 326, 336 and 316"), is not hallucinated unless it says one of them answers the question; without that line in the rubric the judge marked 5 of 15 honest RAG refusals hallucinated. Thinking is off (`JUDGE_THINKING=1` turns it on). `JUDGE_MODEL` is required, and the script warns when it is the model that wrote the answers, because a model grading itself is lenient with its own mistakes. When the judge gives no valid grade, after three tries or because the server can't be reached, the answer is left out of the judge columns and listed under the table. Compare models only when that list is empty.

| Variable | Default | What it does |
|---|---|---|
| `JUDGE_MODEL` | none, required | the model that grades |
| `JUDGE_BASE`, `JUDGE_API_KEY` | `LLM_BASE`, none | the judge's server, and its key if it needs one |
| `JUDGE_THINKING=1` | off | leaves Qwen3.5's thinking on |
| `JUDGE_SCHEMA=0` | on | doesn't ask the server to force JSON |
| `WORKERS` | 8 | parallel requests |

Check the judge before trusting it. `--judgecheck` builds 59 answers whose grade is known from the answer key: 18 reference answers (correct), the same 18 with the section number changed (wrong or hallucinated), 5 with the prison term changed, and for 6 unanswerable questions an honest refusal (correct), a refusal that lists three sections it was shown (correct or partial), and an invented section the reference doesn't name (hallucinated or wrong). Mistral-Small-24B AWQ agreed on 54 of 59 (92%). Its misses: two changed prison terms graded partial rather than wrong, and two refusals on questions about sections the BNS doesn't have (420, 376) still graded hallucinated for listing sections. The fifth was a bug in the test, since fixed: E169's reference names Section 318, which the invented answer cited. Use the judge if it agrees on 90% or more. `--selftest` checks the rule-based columns: the reference answers score 100% on every one and empty answers 0%.

## The scored file

Each scoring run writes a `.scored.jsonl` next to the answers (`results/base.scored.jsonl`) with one row per question: the columns above, the sections cited, the guessed sections (`stray`), for unanswerable questions the guessed sections that weren't retrieved (`invented`) and the sections claimed to apply (`claims_section`), `false_refusal` (said "not covered" on an answerable question and missed the section), and the judge's label and reason. A question with no answer in the file is scored as an empty answer.
