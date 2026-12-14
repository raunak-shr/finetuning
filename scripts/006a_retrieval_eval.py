"""Step 6a: compare retrieval methods on the frozen exam, before building one (in Pinecone or anywhere else).

python scripts/006a_retrieval_eval.py data/eval/v3/eval.jsonl data/interim/sections.jsonl data/interim/facts.jsonl
python scripts/006a_retrieval_eval.py ... --hyde      # also try HyDE: needs an LLM server (LLM_BASE, LLM_MODEL)
Writes results/retrieval_eval.json with every question's rank of its gold section under every method.

No LLM is needed without --hyde. Methods, all ranking SECTIONS, all with named sections pinned first (as 006b does):
  dense-chunks   bge-m3 over ~392 section chunks (006b --rag with RETRIEVER=chunks)
  dense-facts    bge-m3 over the 1,316 facts, each prefixed with its section and title; a section scores its best fact
  bm25           keyword search over the same chunks
  hybrid         reciprocal rank fusion of the three above
  hybrid+rerank  bge-reranker-v2-m3 re-orders hybrid's top 30, reading each section's best chunk
  (+hyde)        with --hyde: the model first rewrites each question as the statute text that would answer it, and
                 that rewrite is searched too; added to hybrid and hybrid+rerank as extra variants

Recall here counts sections. 006b gives the model TOP_K chunks, and a long section's parts (S.2 has six) can take
several of them, so the recall 006b prints for the same method can be a little lower.

Env: EMBED_MODEL (default BAAI/bge-m3; "tfidf" for a no-GPU dry run), RERANK_MODEL (default BAAI/bge-reranker-v2-m3;
"none" to skip), RERANK_POOL (default 30), EMBED_DEVICE (default: a GPU with 3 GB free, else CPU, for both models;
a vLLM server for --hyde started with --gpu-memory-utilization 0.9 leaves too little, so stop it or start it lower).
"""
import importlib.util, json, math, os, re, sys
from collections import defaultdict

# The scorer's citation parser, so "a question that names a BNS section" means the same thing here as in 006b and 005d
_spec = importlib.util.spec_from_file_location("metrics", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                       "005d_metrics.py"))
metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics)

eval_path, sections_path, facts_path = sys.argv[1], sys.argv[2], sys.argv[3]
USE_HYDE = "--hyde" in sys.argv
OUT = os.getenv("OUT", "results/retrieval_eval.json")
POOL = int(os.getenv("RERANK_POOL", "30"))
KS = (1, 3, 5, 8)

items = [json.loads(l) for l in open(eval_path, encoding="utf-8")]
sections = [json.loads(l) for l in open(sections_path, encoding="utf-8")]
facts = [json.loads(l) for l in open(facts_path, encoding="utf-8")]
title = {s["section"]: s["title"] for s in sections}
answerable = [it for it in items if it["category"] != "unanswerable"]
questions = [it["question"] for it in answerable]
gold = [{int(re.match(r"\d+", g).group()) for g in it["gold"]} for it in answerable]

# ---------- units ----------
def make_chunks(size=2500):                                   # same chunking as 006b
    out = []
    for s in sections:
        part, parts = "", []
        for line in s["text"].split("\n"):
            if part and len(part) + len(line) > size:
                parts.append(part); part = ""
            part += line + "\n"
        parts.append(part)
        for k, p in enumerate(parts, 1):
            out.append({"section": s["section"], "text": f"Section {s['section']} ({s['title']}):\n{p.strip()}"})
    return out
chunks = make_chunks()
fact_texts = [f"Section {f['section']} ({title[f['section']]}): " + (f"{f['context']} " if f.get("context") else "")
              + f["text"] for f in facts]
fact_sec = [f["section"] for f in facts]

# ---------- named sections (pinned first) ----------
def named(q):
    """BNS sections the question names, in 006b's order; IPC references ("IPC Section 124") and sections the BNS
    doesn't have (420) don't count."""
    return [n for n in sorted(int(b) for b in metrics.bases(metrics.cited(q))) if n in title]

# ---------- scoring helpers ----------
def rank_sections(unit_scores, unit_secs):
    best = {}
    for sc, sec in zip(unit_scores, unit_secs):
        if sc > best.get(sec, -1e9):
            best[sec] = sc
    return sorted(best, key=lambda s: -best[s])

def pin(q, ranking):
    return list(dict.fromkeys(named(q) + ranking))

def rrf(*rankings, k=60):
    sc = defaultdict(float)
    for r in rankings:
        for i, s in enumerate(r):
            sc[s] += 1 / (k + i + 1)
    return sorted(sc, key=lambda s: -sc[s])

# ---------- embedders ----------
def pick_device(torch):
    """EMBED_DEVICE if set, else the GPU with the most free memory if that is over 3 GB, else CPU (as in 006b)."""
    if os.getenv("EMBED_DEVICE"):
        return os.getenv("EMBED_DEVICE")
    free = {i: torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}
    best = max(free, key=free.get, default=None)
    return f"cuda:{best}" if best is not None and free[best] > 3 * 2**30 else "cpu"

def dense_encoder():
    name = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    if name == "tfidf":
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            sys.exit("EMBED_MODEL=tfidf needs scikit-learn, which the project doesn't install. Run with:\n"
                     "  uv run --with scikit-learn python scripts/006a_retrieval_eval.py ...")
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        vec.fit([c["text"] for c in chunks] + fact_texts)
        print("Dense stand-in: TF-IDF (dry run)")
        return lambda texts: vec.transform(texts)
    import torch
    from sentence_transformers import SentenceTransformer
    dev = pick_device(torch)
    m = SentenceTransformer(name, device="cpu")
    if dev != "cpu":
        m.half()
    m.to(dev)
    print(f"Dense: {name} on {dev}")
    return lambda texts: m.encode(texts, device=dev, normalize_embeddings=True, batch_size=16, show_progress_bar=False)

def sims(Q, D):
    s = Q @ D.T
    return s.toarray() if hasattr(s, "toarray") else s

def bm25_scores(qs, docs):
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    try:
        from rank_bm25 import BM25Okapi
        bm = BM25Okapi([tok(d) for d in docs])
        return [bm.get_scores(tok(q)) for q in qs]
    except ImportError:                                        # plain BM25, no package needed
        D = [tok(d) for d in docs]
        N, avg = len(D), sum(map(len, D)) / len(D)
        df = defaultdict(int)
        for d in D:
            for w in set(d):
                df[w] += 1
        tf = [defaultdict(int) for _ in D]
        for i, d in enumerate(D):
            for w in d:
                tf[i][w] += 1
        out = []
        for q in qs:
            row = []
            for i, d in enumerate(D):
                s = 0.0
                for w in set(tok(q)):
                    if w in tf[i]:
                        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                        f = tf[i][w]
                        s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(d) / avg))
                row.append(s)
            out.append(row)
        return out

# ---------- optional HyDE (--hyde) ----------
def hyde(qs):
    """Each question rewritten as statute text. The first rewrite is tried alone, so a server that isn't up stops the
    run before anything is embedded; after that, a failed rewrite falls back to the question itself."""
    if not os.getenv("LLM_BASE") or not os.getenv("LLM_MODEL"):
        sys.exit("--hyde needs LLM_BASE and LLM_MODEL for the server that writes the rewrites.")
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    cl = OpenAI(base_url=os.environ["LLM_BASE"], api_key="none", max_retries=4)
    def one(q):
        try:
            r = cl.chat.completions.create(
                model=os.environ["LLM_MODEL"], temperature=0, max_tokens=200,
                messages=[{"role": "user", "content": "Write, in the style of an Indian criminal statute, the provision "
                           "that would answer this question: what the offence is called, its elements and its "
                           "punishment. Do not give any section number.\n\nQuestion: " + q}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"[:200]
        text = re.sub(r"(?s)<think>.*?(?:</think>|$)", "", r.choices[0].message.content or "").strip()
        return (text or None), (None if text else "empty rewrite")
    first = one(qs[0])
    if first[0] is None:
        sys.exit(f"--hyde: the first rewrite failed ({first[1]}). Is the server at {os.environ['LLM_BASE']} up?")
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [first] + list(ex.map(one, qs[1:]))
    failed = [e for t, e in res if t is None]
    if failed:
        print(f"HyDE: {len(failed)} rewrites failed and use the plain question instead (first error: {failed[0]})")
    print(f"HyDE: rewrote {len(qs) - len(failed)} questions with {os.environ['LLM_MODEL']}")
    return [t if t is not None else q for (t, _), q in zip(res, qs)]

# ---------- run ----------
H = hyde(questions) if USE_HYDE else None
enc = dense_encoder()
C, F, Q = enc([c["text"] for c in chunks]), enc(fact_texts), enc(questions)
S_chunk, S_fact = sims(Q, C), sims(Q, F)
B = bm25_scores(questions, [c["text"] for c in chunks])
csec = [c["section"] for c in chunks]

R = {"dense-chunks": [], "dense-facts": [], "bm25": [], "hybrid": []}
for i, q in enumerate(questions):
    a = rank_sections(S_chunk[i], csec)
    b = rank_sections(S_fact[i], fact_sec)
    c = rank_sections(B[i], csec)
    R["dense-chunks"].append(pin(q, a))
    R["dense-facts"].append(pin(q, b))
    R["bm25"].append(pin(q, c))
    R["hybrid"].append(pin(q, rrf(a, b, c)))

if H:
    Hq = enc(H)
    Sh_c, Sh_f = sims(Hq, C), sims(Hq, F)
    R["hybrid+hyde"] = [pin(q, rrf(R["hybrid"][i], rank_sections(Sh_c[i], csec), rank_sections(Sh_f[i], fact_sec)))
                        for i, q in enumerate(questions)]

# best chunk of each section for each question, for the reranker to read
best_chunk = []
for i in range(len(questions)):
    bc = {}
    for j, c in enumerate(chunks):
        if S_chunk[i][j] > bc.get(c["section"], (-1e9, None))[0]:
            bc[c["section"]] = (S_chunk[i][j], c["text"])
    best_chunk.append({s: t for s, (_, t) in bc.items()})

if os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3") != "none":
    import torch
    from sentence_transformers import CrossEncoder
    name = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    dev = pick_device(torch)                                   # checked again: the embedder may now hold a GPU
    try:
        ce = CrossEncoder(name, device=dev, max_length=1024)
    except TypeError:                                          # argument name differs across sentence-transformers versions
        ce = CrossEncoder(name, device=dev)
    if dev != "cpu":
        ce.model.half()
    print(f"Reranker: {name} on {dev}")
    for base_name in [n for n in ("hybrid", "hybrid+hyde") if n in R]:
        out = []
        for i, q in enumerate(questions):
            pinned = named(q)
            pool = [s for s in R[base_name][i] if s not in pinned][:POOL]
            scores = ce.predict([(q, best_chunk[i][s][:3000]) for s in pool], batch_size=16, show_progress_bar=False)
            out.append(pinned + [s for _, s in sorted(zip(scores, pool), key=lambda x: -x[0])]
                       + [s for s in R[base_name][i] if s not in pool and s not in pinned])
        R[base_name + "+rerank"] = out

# ---------- report ----------
cats = sorted({it["category"] for it in answerable})
def recall(ranks, k, idx):
    return 100 * sum(bool(gold[i] & set(ranks[i][:k])) for i in idx) / len(idx)
allidx = [i for i, it in enumerate(answerable) if it["category"] != "section_lookup"]   # lookups are pinned: always 100%
sc_idx = [i for i, it in enumerate(answerable) if it["category"] == "scenario"]
print(f"\nRecall of the gold section (excluding section lookups, {len(allidx)} questions); scenarios in brackets")
print(f"{'method':22}" + "".join(f"{'@' + str(k):>15}" for k in KS))
for name, ranks in R.items():
    print(f"{name:22}" + "".join(f"{recall(ranks, k, allidx):7.1f} ({recall(ranks, k, sc_idx):4.0f})" for k in KS))
print("\nRecall@8 by category:")
print(f"{'method':22}" + "".join(f"{c[:12]:>13}" for c in cats))
for name, ranks in R.items():
    print(f"{name:22}" + "".join(f"{recall(ranks, 8, [i for i, it in enumerate(answerable) if it['category'] == c]):12.0f}%" for c in cats))

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"questions": [{"id": it["id"], "category": it["category"], "gold": sorted(g),
                              "rank": {n: next((r + 1 for r, s in enumerate(R[n][i]) if s in g), None) for n in R}}
                             for i, (it, g) in enumerate(zip(answerable, gold))]}, fh, indent=1)
print(f"\nPer-question ranks -> {OUT}")
