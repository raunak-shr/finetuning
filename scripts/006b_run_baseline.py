"""Step 6b: have a model sit the exam, from memory or with retrieved BNS sections (RAG).

python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base.jsonl
python scripts/006b_run_baseline.py data/eval/v3/eval.jsonl data/interim/sections.jsonl results/base_rag_facts.jsonl --rag
RETRIEVER=chunks python scripts/006b_run_baseline.py ... results/base_rag.jsonl --rag    # the first RAG baseline
Add --limit 5 to try a few questions first. Then score with 005d_metrics.py.
The retrieval method was chosen with 006a_retrieval_eval.py: searching facts beat searching chunks.

Talks to any OpenAI-compatible server (vLLM on Kaggle, Ollama on the laptop):
  LLM_BASE, LLM_MODEL   the model that answers
  WORKERS               parallel requests (default 8; use 1 for Ollama on 4 GB)
  THINKING=1            leave Qwen3.5's thinking mode on (default: off). Thinking needs room, so MAX_TOKENS
                        goes from 400 to 4096, and vLLM's --max-model-len must hold the prompt plus that.
  MAX_TOKENS            answer length limit (default 400, or 4096 with THINKING=1)
  EMBED_MODEL           retrieval model for --rag (default BAAI/bge-m3). "tfidf" needs no GPU or model download,
                        only scikit-learn, which the project doesn't install: uv run --with scikit-learn python ...
  EMBED_DEVICE          where the embedder runs (default: a GPU with 3 GB free, else CPU; start vLLM with
                        CUDA_VISIBLE_DEVICES=0 so GPU 1 stays free for it)
  RETRIEVER             "facts" (default): search the 1,316 facts, rank sections by their best fact, and give the
                        model each top section's chunk that holds that fact. "chunks": search the chunks directly
                        (the first baseline). 006a measured facts at 93.7% recall@8 vs 90.3% for chunks.
  FACTS                 facts file for RETRIEVER=facts (default: facts.jsonl next to sections.jsonl)
  TOP_K                 retrieved sections (facts) or chunks (chunks) per question (default 8; a prompt is
                        ~1,100 tokens typically, ~5,000 at most)
The model only ever sees the questions: answer keys never leave eval.jsonl.

Rerunning the same command resumes: answered questions are kept, and ones that failed are tried again.
"""
import importlib.util, json, os, re, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

# The scorer's citation parser, so "a question that names a BNS section" means the same thing here as in scoring
_spec = importlib.util.spec_from_file_location("metrics", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                       "005d_metrics.py"))
metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics)

eval_path, sections_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
USE_RAG = "--rag" in sys.argv
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
TOP_K = int(os.getenv("TOP_K", "8"))
RETRIEVER = os.getenv("RETRIEVER", "facts")
if RETRIEVER not in ("facts", "chunks"):
    sys.exit(f"RETRIEVER must be 'facts' or 'chunks', not {RETRIEVER!r}")
FACTS_PATH = os.getenv("FACTS", os.path.join(os.path.dirname(sections_path), "facts.jsonl"))
MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
THINKING = os.getenv("THINKING") == "1"
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096" if THINKING else "400"))
client = OpenAI(base_url=os.getenv("LLM_BASE", "http://localhost:11434/v1"), api_key="none",
                max_retries=4)                                # retries network errors, 429 and 5xx with backoff
EXTRA = None if THINKING else {"chat_template_kwargs": {"enable_thinking": False}}

# The citation format is described, not shown with a real number: small models copy example numbers.
SYSTEM = ("You are an expert on the Bharatiya Nyaya Sanhita, 2023 (BNS), India's criminal code, which replaced the "
          "Indian Penal Code on 1 July 2024. Answer in 1-3 sentences. Cite the BNS section, with its sub-section "
          "where relevant, written as 'Section <number>(<sub-section>) of the BNS'. If the BNS does not cover the "
          "question, say so plainly instead of guessing.")
SYSTEM_RAG = SYSTEM + (" Answer only from the BNS text provided below the question. If that text does not answer "
                       "the question, say that the BNS does not cover it.")

items = [json.loads(l) for l in open(eval_path, encoding="utf-8")]
if LIMIT:
    items = items[:LIMIT]

# ---------- Retrieval ----------
def make_chunks(sections, size=2500):
    """One chunk per section; long sections (S.2 is 12,700 characters) split at line breaks into ~2,500-character parts."""
    chunks = []
    for s in sections:
        head = f"Section {s['section']} ({s['title']})"
        part, parts = "", []
        for line in s["text"].split("\n"):
            if part and len(part) + len(line) > size:
                parts.append(part)
                part = ""
            part += line + "\n"
        parts.append(part)
        for k, p in enumerate(parts, 1):
            label = head if len(parts) == 1 else f"{head}, part {k} of {len(parts)}"
            chunks.append({"section": s["section"], "label": label, "text": f"{label}:\n{p.strip()}"})
    return chunks

def embed_device(torch):
    """EMBED_DEVICE if set, else the GPU with the most free memory if that is over 3 GB, else CPU."""
    if os.getenv("EMBED_DEVICE"):
        return os.getenv("EMBED_DEVICE")
    free = {i: torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}
    best = max(free, key=free.get, default=None)
    return f"cuda:{best}" if best is not None and free[best] > 3 * 2**30 else "cpu"

def embedder():
    name = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    if name == "tfidf":                                        # no model download, no GPU: for laptop trials
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            sys.exit("EMBED_MODEL=tfidf needs scikit-learn, which the project doesn't install. Run with:\n"
                     "  uv run --with scikit-learn python scripts/006b_run_baseline.py ...")
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        print("Embedder: TF-IDF")
        return vec.fit_transform, vec.transform
    import torch
    from sentence_transformers import SentenceTransformer
    device = embed_device(torch)
    model = SentenceTransformer(name, device="cpu")           # load on CPU, halve on GPU: bge-m3 is 2.3 GB in fp32
    if device.startswith("cuda"):
        model.half()
    model.to(device)
    print(f"Embedder: {name} on {device}")
    enc = lambda texts: model.encode(texts, device=device, normalize_embeddings=True, batch_size=16,
                                     show_progress_bar=False)   # device= stops older versions moving it back to CPU
    return enc, enc

def retrieve_all(questions, chunks):
    """Top TOP_K chunks per question. A question that names a BNS section ("What does Section 157 cover?") gets that
    section first, because embedding models match numbers poorly. References to the IPC or another law don't count,
    and neither do sections the BNS doesn't have (420), so unanswerable questions get no help."""
    fit_encode, encode = embedder()
    C = fit_encode([c["text"] for c in chunks])
    Q = encode(questions)
    scores = Q @ C.T
    scores = scores.toarray() if hasattr(scores, "toarray") else scores
    by_section = defaultdict(list)
    for j, c in enumerate(chunks):
        by_section[c["section"]].append(j)
    out, pinned = [], 0
    for q, row in zip(questions, scores):
        named = [j for num in sorted(int(b) for b in metrics.bases(metrics.cited(q)))
                 for j in sorted(by_section.get(num, []), key=lambda j: -row[j])]     # S.2's best parts first
        pinned += bool(named)
        ranked = sorted(range(len(chunks)), key=lambda j: -row[j])
        out.append([chunks[j] for j in list(dict.fromkeys(named + ranked))[:TOP_K]])
    return out, pinned

def named_sections(q):
    return sorted(int(b) for b in metrics.bases(metrics.cited(q)))

def retrieve_facts(questions, chunks, sections, facts):
    """Rank sections by their best-matching fact (006a's winner), pin named sections first, and return, for each of
    the top TOP_K sections, the chunk that holds its best fact (S.2 has six chunks; the one with the matching
    definition goes in). Same pinning rule as retrieve_all."""
    title = {s["section"]: s["title"] for s in sections}
    texts = [f"Section {f['section']} ({title[f['section']]}): " + (f"{f['context']} " if f.get("context") else "")
             + f["text"] for f in facts]
    fit_encode, encode = embedder()
    F = fit_encode(texts)
    Q = encode(questions)
    scores = Q @ F.T
    scores = scores.toarray() if hasattr(scores, "toarray") else scores
    norm = lambda t: " ".join(t.split())
    by_section = defaultdict(list)
    for c in chunks:
        by_section[c["section"]].append(c)
    def chunk_for(sec, fact_i):
        parts = by_section[sec]
        if len(parts) == 1 or fact_i is None:
            return parts[0]
        ft = norm(facts[fact_i]["text"])[:200]
        return next((c for c in parts if ft in norm(c["text"])), parts[0])
    out, pinned = [], 0
    for q, row in zip(questions, scores):
        best = {}                                             # section -> (score, fact index)
        for i, sc in enumerate(row):
            sec = facts[i]["section"]
            if sc > best.get(sec, (float("-inf"), None))[0]:
                best[sec] = (sc, i)
        named = [n for n in named_sections(q) if n in title]
        pinned += bool(named)
        order = list(dict.fromkeys(named + sorted(best, key=lambda s: -best[s][0])))[:TOP_K]
        out.append([chunk_for(s, best.get(s, (None, None))[1]) for s in order])
    return out, pinned

# ---------- Resume (before retrieval, so a wrong output file stops the run before the embedder loads) ----------
kept, dropped = [], 0
if os.path.exists(out_path):
    for l in open(out_path, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            row = json.loads(l)
        except json.JSONDecodeError:                          # a line cut off when a session stopped mid-write
            dropped += 1
            continue
        if row.get("error"):                                  # failed last time: try it again
            dropped += 1
            continue
        kept.append(row)
    other = {r["model"] for r in kept if r.get("model")} - {MODEL}
    if other:
        sys.exit(f"{out_path} holds answers from {sorted(other)}, not {MODEL}. Write to another file.")
    if any(("retrieved" in r) != USE_RAG for r in kept):
        sys.exit(f"{out_path} holds answers written {'without' if USE_RAG else 'with'} --rag. Write to another file.")
    if USE_RAG and any(r.get("retriever", "chunks") != RETRIEVER for r in kept):   # first baseline had no field: chunks
        sys.exit(f"{out_path} holds answers from a different retriever than RETRIEVER={RETRIEVER}. "
                 f"Write to another file.")
    if dropped:                                               # rewrite without them, so each id appears once
        with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(out_path + ".tmp", out_path)
done_ids = {r["id"] for r in kept}
todo = [it for it in items if it["id"] not in done_ids]

retrieved = {}
if USE_RAG:
    sections = [json.loads(l) for l in open(sections_path, encoding="utf-8")]
    chunks = make_chunks(sections)
    if RETRIEVER == "facts":
        facts = [json.loads(l) for l in open(FACTS_PATH, encoding="utf-8")]
        print(f"Retrieval: {len(facts)} facts from {len(sections)} sections; top {TOP_K} sections per question, "
              f"each as the chunk holding its best fact")
        tops, pinned = retrieve_facts([it["question"] for it in items], chunks, sections, facts)
    else:
        print(f"Retrieval: {len(chunks)} chunks from {len(sections)} sections, top {TOP_K} per question")
        tops, pinned = retrieve_all([it["question"] for it in items], chunks)
    for it, top in zip(items, tops):
        retrieved[it["id"]] = top
    print(f"{pinned} questions name a BNS section, which goes in first")
    # How often the right section was retrieved at all: RAG can't answer what it never sees
    by_cat = {}
    for it in items:
        if it["category"] == "unanswerable":
            continue
        golds = {int(re.match(r"\d+", g).group()) for g in it["gold"]}
        by_cat.setdefault(it["category"], []).append(bool(golds & {c["section"] for c in retrieved[it["id"]]}))
    allv = [v for vs in by_cat.values() for v in vs]
    if allv:
        print(f"Gold section among the top {TOP_K}: {100 * sum(allv) / len(allv):.1f}% overall  |  " +
              "  ".join(f"{k} {100 * sum(v) / len(v):.0f}%" for k, v in sorted(by_cat.items())))

print(f"{len(todo)} questions to answer ({len(done_ids)} already in {out_path}"
      + (f"; {dropped} failed or broken rows dropped to retry" if dropped else "") + ")")

# ---------- Answering ----------
def ask(it):
    if USE_RAG:
        context = "\n\n".join(c["text"] for c in retrieved[it["id"]])
        messages = [{"role": "system", "content": SYSTEM_RAG},
                    {"role": "user", "content": f"Question: {it['question']}\n\nBNS text:\n{context}"}]
    else:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["question"]}]
    try:
        r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=MAX_TOKENS,
                                           messages=messages, extra_body=EXTRA)
    except Exception as e:                                    # still failing after the client's retries
        return {"id": it["id"], "model": MODEL, "answer": "", "error": f"{type(e).__name__}: {e}"[:200]}
    answer = (r.choices[0].message.content or "").strip()
    answer = re.sub(r"(?s)<think>.*?(?:</think>|$)", "", answer).strip()       # thinking text, even cut off
    row = {"id": it["id"], "model": MODEL, "answer": answer}
    if USE_RAG:
        row["retrieved"] = [c["label"] for c in retrieved[it["id"]]]
        row["retriever"] = RETRIEVER
    return row

os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
lock, n = threading.Lock(), 0
def run(it):
    global n
    row = ask(it)
    with lock:                                                # write as we go, so a cut-off session loses nothing
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        print(f"\r{n}/{len(todo)} answered", end="", flush=True)
    return row

with ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "8"))) as ex:
    rows = list(ex.map(run, todo))
print()
errors = [r["id"] for r in rows if r.get("error")]
empty = [r["id"] for r in rows if not r["answer"] and not r.get("error")]
if errors:
    first = next(r["error"] for r in rows if r.get("error"))
    print(f"{len(errors)} failed: {errors[:10]}\n  first error: {first}\n"
          f"  Rerun the same command to retry them.")
if empty:
    print(f"{len(empty)} empty answers (thinking may have used all {MAX_TOKENS} tokens): {empty[:10]}")
print(f"Wrote {out_path}. Score it with a different, stronger model as the judge:\n"
      f"  JUDGE_MODEL=... python scripts/005d_metrics.py {eval_path} {out_path} --judge")
