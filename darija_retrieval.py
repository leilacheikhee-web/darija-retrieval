"""darija_retrieval.py: can search find the right answer when the question is in Darija?

Builds a cross-script and cross-lingual retrieval benchmark from the human-reviewed
parallel sentences of the Darija Open Dataset (DODa, CC BY-NC 4.0, downloaded at run
time and not redistributed). Every DODa row has the same sentence in Darija written in
Latin letters (Arabizi), in Darija written in Arabic script, and in English.

The 48,818 complete rows are split 90/10 with the same seed as darija-tokenizer-tax.
The 4,881 held-out rows are both the queries and the search pool: for a query in one
form, the right answer is the same row in another form, among 4,881 candidates.

Tasks
  arabizi -> arabic   same language, different script (a WhatsApp user searching
                      Arabic-script documents)
  arabizi -> english  different language and script
  arabic  -> english  different language

Methods
  BM25 on words, BM25 on character n-grams, BM25 after a transliterator learned from the
  training split, six open multilingual embedding models, a hybrid (reciprocal rank
  fusion), and multilingual-e5-small fine-tuned on the training split.

Every run is logged to MLflow (sqlite:///mlflow.db) when mlflow is installed, and always written to
results/retrieval.csv.

Usage:
    pip install sentence-transformers scipy mlflow
    python darija_retrieval.py              # full run (GPU recommended)
    python darija_retrieval.py --smoke      # tiny synthetic run for testing the code
"""
import argparse
import collections
import csv
import io
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
import urllib.request

import numpy as np
import scipy.sparse as sp

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DODA_URL = "https://raw.githubusercontent.com/darija-open-dataset/dataset/main/sentences/sentences.csv"
SEED = 0
TEST_SHARE = 0.10
FIELDS = ("eng", "lat", "ar")
TASKS = (("lat", "ar"), ("lat", "eng"), ("ar", "eng"))
NAMES = {"lat": "arabizi", "ar": "arabic", "eng": "english"}
KS = (1, 5, 10)

# Open, ungated embedding models. prefix = (query prefix, passage prefix).
EMBEDDERS = {
    "paraphrase-multilingual-MiniLM-L12-v2": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ("", "")),
    "LaBSE": ("sentence-transformers/LaBSE", ("", "")),
    "multilingual-e5-small": ("intfloat/multilingual-e5-small", ("query: ", "passage: ")),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", ("query: ", "passage: ")),
    "multilingual-e5-large": ("intfloat/multilingual-e5-large", ("query: ", "passage: ")),
    "bge-m3": ("BAAI/bge-m3", ("", "")),
}
FINETUNE_BASE = "multilingual-e5-small"


# ---------------------------------------------------------------- data

def load_rows(path=None):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
    else:
        with urllib.request.urlopen(DODA_URL, timeout=60) as r:
            text = r.read().decode("utf-8")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        lat, eng, ar = (r.get("darija") or "").strip(), (r.get("eng") or "").strip(), (r.get("darija_ar") or "").strip()
        if lat and eng and ar:
            rows.append((eng, lat, ar))
    return rows


def split(rows):
    """Same split as darija-tokenizer-tax/train_darija_bpe.py."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    n_test = int(len(rows) * TEST_SHARE)
    return rows[n_test:], rows[:n_test]


def as_dicts(rows):
    return [dict(zip(FIELDS, r)) for r in rows]


# ---------------------------------------------------------------- normalization

AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
                        "ـ": "", "ک": "ك", "ی": "ي", "ڤ": "ف", "گ": "ك", "پ": "ب", "چ": "ش"})
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
REPEAT = re.compile(r"(.)\1{2,}")


def norm(text, field):
    t = unicodedata.normalize("NFKC", text).lower()
    if field == "ar":
        t = AR_DIACRITICS.sub("", t).translate(AR_MAP)
    t = PUNCT.sub(" ", t.replace("_", " "))
    t = REPEAT.sub(r"\1\1", t)  # "bzzzaf" -> "bzzaf"
    return " ".join(t.split())


def words(text):
    return text.split()


def char_ngrams(text, lo=2, hi=4):
    out = []
    for w in text.split():
        w = f"#{w}#"
        for n in range(lo, hi + 1):
            out.extend(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
    return out


# ---------------------------------------------------------------- transliteration

# Fallback rules for Arabizi words the learned lexicon has never seen.
DIGRAPHS = [("ch", "ش"), ("sh", "ش"), ("kh", "خ"), ("gh", "غ"), ("ou", "و"), ("th", "ث"), ("dh", "ذ")]
SINGLE = {"2": "ء", "3": "ع", "5": "خ", "7": "ح", "8": "غ", "9": "ق", "b": "ب", "t": "ت", "j": "ج", "d": "د",
          "r": "ر", "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
          "w": "و", "y": "ي", "g": "ك", "p": "ب", "v": "ف", "x": "كس", "c": "ك",
          "a": "ا", "e": "", "i": "ي", "o": "و", "u": "و"}


def rule_translit(word):
    out, i = [], 0
    while i < len(word):
        two = word[i:i + 2]
        hit = next((ar for lat, ar in DIGRAPHS if two == lat), None)
        if hit:
            out.append(hit)
            i += 2
            continue
        ch = word[i]
        if ch in "aeiou" and 0 < i < len(word) - 1 and ch != "i" and ch != "o" and ch != "u":
            i += 1  # short vowel inside a word is not written
            continue
        out.append(SINGLE.get(ch, ch))
        i += 1
    return "".join(out)


class Transliterator:
    """Arabizi -> Arabic script, learned from the training split.

    For each training row whose Arabizi and Arabic versions have the same number of words,
    words are aligned by position and counted. Each Arabizi word maps to its most frequent
    Arabic spelling. Unseen words fall back to the rules above.
    """

    def __init__(self, train):
        counts = collections.defaultdict(collections.Counter)
        aligned = 0
        for r in train:
            lw, aw = words(norm(r["lat"], "lat")), words(norm(r["ar"], "ar"))
            if len(lw) == len(aw):
                aligned += 1
                for a, b in zip(lw, aw):
                    counts[a][b] += 1
        self.lexicon = {w: c.most_common(1)[0][0] for w, c in counts.items()}
        self.aligned_share = aligned / max(1, len(train))

    def __call__(self, text):
        return " ".join(self.lexicon.get(w) or rule_translit(w) for w in words(norm(text, "lat")))

    def oov_rate(self, texts):
        ws = [w for t in texts for w in words(norm(t, "lat"))]
        return sum(w not in self.lexicon for w in ws) / max(1, len(ws))


# ---------------------------------------------------------------- BM25

class BM25:
    def __init__(self, docs_tokens, k1=1.2, b=0.75):
        self.vocab = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs_tokens):
            for t, c in collections.Counter(toks).items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        n, v = len(docs_tokens), len(self.vocab)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(n, v), dtype=np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean() if n else 1.0
        df = np.bincount(tf.indices, minlength=v)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.weights = sp.csr_matrix((w, (tf.row, tf.col)), shape=(n, v), dtype=np.float32)

    def scores(self, queries_tokens):
        rows, cols = [], []
        for i, toks in enumerate(queries_tokens):
            for t in set(toks):
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        q = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(queries_tokens), len(self.vocab)))
        return (q @ self.weights.T).toarray()


# ---------------------------------------------------------------- evaluation

def topk(scores, k):
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def evaluate(ranked, gold_keys, doc_keys):
    """ranked: (n_queries, >=10) doc indices. A hit is any doc whose normalized text equals
    the gold one, so exact duplicates in the pool are not counted as misses."""
    hits = {k: 0 for k in KS}
    mrr = 0.0
    for qi, row in enumerate(ranked):
        first = next((r for r, d in enumerate(row[:10]) if doc_keys[d] == gold_keys[qi]), None)
        if first is not None:
            mrr += 1.0 / (first + 1)
            for k in KS:
                hits[k] += first < k
    n = len(ranked)
    out = {f"recall_at_{k}": hits[k] / n for k in KS}
    out["mrr_at_10"] = mrr / n
    return out


def rrf(rank_lists, n_docs, k=60, depth=100):
    fused = np.zeros((rank_lists[0].shape[0], n_docs), dtype=np.float32)
    for ranks in rank_lists:
        for r in range(min(depth, ranks.shape[1])):
            np.add.at(fused, (np.arange(ranks.shape[0]), ranks[:, r]), 1.0 / (k + r + 1))
    return fused


# ---------------------------------------------------------------- embeddings

def load_st(repo, device):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(repo, device=device)
    if device == "cuda":
        m.half()
    return m


def encode(model, texts, prefix, batch=256):
    return model.encode([prefix + t for t in texts], batch_size=batch, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def finetune(model, train, device, epochs=1, batch=128, lr=3e-5, temp=0.05, prefixes=("query: ", "passage: "), log=print):
    """Symmetric in-batch-negatives contrastive loss (InfoNCE) over the three directions.
    Written as a plain torch loop so it does not depend on one sentence-transformers API."""
    import torch
    import torch.nn.functional as F
    model.float()
    model.train()
    pairs = [(r[a], r[b]) for r in train for a, b in TASKS]
    random.Random(SEED).shuffle(pairs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    steps = epochs * math.ceil(len(pairs) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    qp, pp = prefixes

    def embed(texts):
        prep = getattr(model, "preprocess", None) or model.tokenize
        feats = prep(texts)
        feats = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in feats.items()}
        return F.normalize(model(feats)["sentence_embedding"], dim=-1)

    step, t0, losses = 0, time.time(), []
    for _ in range(epochs):
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                q = embed([qp + a for a, _ in chunk])
                p = embed([pp + b for _, b in chunk])
                logits = q @ p.T / temp
                labels = torch.arange(len(chunk), device=device)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0 or step == steps:
                log(f"  finetune step {step}/{steps} loss {np.mean(losses[-100:]):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    if device == "cuda":
        model.half()
    return {"train_pairs": len(pairs), "steps": steps, "final_loss": float(np.mean(losses[-100:])),
            "train_seconds": time.time() - t0, "epochs": epochs, "batch": batch, "lr": lr, "temperature": temp}


# ---------------------------------------------------------------- tracking

class Tracker:
    def __init__(self, experiment):
        self.rows = []
        try:
            import mlflow
            mlflow.set_tracking_uri("sqlite:///" + os.path.join(HERE, "mlflow.db"))
            mlflow.set_experiment(experiment)
            self.mlflow = mlflow
        except Exception as exc:
            print(f"mlflow not used ({type(exc).__name__}); results go to CSV only", file=sys.stderr)
            self.mlflow = None

    def log(self, task, method, metrics, params=None):
        row = {"task": task, "method": method, **{k: round(v, 4) for k, v in metrics.items()}}
        self.rows.append(row)
        print(f"{task:<20} {method:<44} R@1 {metrics['recall_at_1']:.3f}  R@10 {metrics['recall_at_10']:.3f}  MRR {metrics['mrr_at_10']:.3f}")
        if self.mlflow:
            with self.mlflow.start_run(run_name=f"{task} | {method}"):
                self.mlflow.log_params({"task": task, "method": method, **(params or {})})
                self.mlflow.log_metrics(metrics)

    def export_mlflow(self, path, experiment):
        if not self.mlflow:
            return
        df = self.mlflow.search_runs(experiment_names=[experiment])
        cols = [c for c in df.columns if c.startswith(("params.task", "params.method", "params.family", "metrics."))]
        df[["run_id"] + cols].to_csv(path, index=False)
        print(f"MLflow: {len(df)} runs in experiment '{experiment}', exported to {os.path.basename(path)}")

    def write(self, path):
        keys = ["task", "method", "recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10", "queries_per_second"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)


# ---------------------------------------------------------------- main

def smoke_rows(n=600):
    rng = random.Random(1)
    lex = [("salam", "سلام", "hello"), ("bzaf", "بزاف", "a lot"), ("mzyan", "مزيان", "good"), ("dar", "دار", "house"),
           ("lbhar", "البحر", "the sea"), ("ghda", "غدا", "tomorrow"), ("3afak", "عافاك", "please"),
           ("7na", "حنا", "we"), ("bghit", "بغيت", "i want"), ("nmchi", "نمشي", "to go"), ("lkhobz", "الخبز", "the bread"),
           ("dakhla", "الداخلة", "dakhla"), ("sbe7", "الصباح", "the morning"), ("flous", "فلوس", "money")]
    rows = []
    for i in range(n):
        picks = [rng.choice(lex) for _ in range(rng.randint(2, 5))] + [(f"w{i}", f"ك{i}", f"x{i}")]
        rows.append((" ".join(p[2] for p in picks), " ".join(p[0] for p in picks), " ".join(p[1] for p in picks)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data", default=os.path.join(HERE, "sentences.csv"))
    ap.add_argument("--models", default=",".join(EMBEDDERS))
    ap.add_argument("--no-finetune", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    except ImportError:
        device, gpu = "cpu", "none"

    rows = smoke_rows() if args.smoke else load_rows(args.data)
    train_rows, test_rows = split(rows)
    train, test = as_dicts(train_rows), as_dicts(test_rows)
    print(f"device {device} ({gpu})")
    print(f"rows {len(rows)}  train {len(train)}  test (queries = pool) {len(test)}")

    keys = {f: [norm(r[f], f) for r in test] for f in FIELDS}
    train_keys = {f: {norm(r[f], f) for r in train} for f in FIELDS}
    stats = {"rows": len(rows), "train": len(train), "test": len(test), "device": device, "gpu": gpu}
    for f in FIELDS:
        stats[f"distinct_test_{NAMES[f]}"] = len(set(keys[f]))
        stats[f"test_{NAMES[f]}_also_in_train"] = round(sum(k in train_keys[f] for k in keys[f]) / len(test), 4)

    experiment = "darija-retrieval-smoke" if args.smoke else "darija-retrieval"
    tracker = Tracker(experiment)
    ranked_store = {}

    # BM25 baselines
    for qf, df in TASKS:
        task = f"{NAMES[qf]} -> {NAMES[df]}"
        for label, tok in (("BM25 words", words), ("BM25 character n-grams", char_ngrams)):
            t0 = time.time()
            bm = BM25([tok(k) for k in keys[df]])
            ranked = topk(bm.scores([tok(k) for k in keys[qf]]), 100)
            qps = len(test) / (time.time() - t0)
            m = evaluate(ranked, keys[df], keys[df])
            m["queries_per_second"] = qps
            tracker.log(task, label, m, {"family": "lexical"})
            ranked_store[(task, label)] = ranked

    # Transliteration + BM25 (arabizi -> arabic only)
    tr = Transliterator(train)
    stats["translit_lexicon_words"] = len(tr.lexicon)
    stats["translit_aligned_train_share"] = round(tr.aligned_share, 4)
    stats["translit_test_oov_rate"] = round(tr.oov_rate([r["lat"] for r in test]), 4)
    task = "arabizi -> arabic"
    translit_q = [norm(tr(r["lat"]), "ar") for r in test]
    stats["translit_exact_sentence_match"] = round(sum(a == b for a, b in zip(translit_q, keys["ar"])) / len(test), 4)
    for label, tok in (("transliterate + BM25 words", words), ("transliterate + BM25 character n-grams", char_ngrams)):
        t0 = time.time()
        bm = BM25([tok(k) for k in keys["ar"]])
        ranked = topk(bm.scores([tok(q) for q in translit_q]), 100)
        m = evaluate(ranked, keys["ar"], keys["ar"])
        m["queries_per_second"] = len(test) / (time.time() - t0)
        tracker.log(task, label, m, {"family": "lexical"})
        ranked_store[(task, label)] = ranked

    # Embeddings
    models = [] if args.smoke else [m for m in args.models.split(",") if m]
    if args.smoke:
        models = ["smoke-tiny"]
    loaded = {}
    for name in models:
        try:
            if name == "smoke-tiny":
                model, prefixes = build_tiny_model(train), ("query: ", "passage: ")
            else:
                repo, prefixes = EMBEDDERS[name]
                model = load_st(repo, device)
        except Exception as exc:
            print(f"skip {name}: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr)
            continue
        loaded[name] = (model, prefixes)
        run_embedder(tracker, ranked_store, name, model, prefixes, test, keys)
        if name != FINETUNE_BASE and name != "smoke-tiny":
            del loaded[name]
            free(device)

    # Hybrid: best lexical + best embedding for arabizi -> arabic
    task = "arabizi -> arabic"
    emb = [r for r in tracker.rows if r["task"] == task and r["method"] in models]
    if emb:
        best = max(emb, key=lambda r: r["mrr_at_10"])["method"]
        fused = rrf([ranked_store[(task, "transliterate + BM25 character n-grams")], ranked_store[(task, best)]], len(test))
        m = evaluate(topk(fused, 10), keys["ar"], keys["ar"])
        tracker.log(task, f"hybrid: transliterate + BM25 char n-grams + {best}", m, {"family": "hybrid"})

    # Fine-tune
    base = "smoke-tiny" if args.smoke else FINETUNE_BASE
    if not args.no_finetune and base in loaded:
        model, prefixes = loaded[base]
        info = finetune(model, train, device, epochs=args.epochs, batch=32 if args.smoke else 128, prefixes=prefixes)
        stats["finetune"] = {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in info.items()}
        run_embedder(tracker, ranked_store, f"{base} fine-tuned on DODa train", model, prefixes, test, keys,
                     params={k: v for k, v in info.items() if k != "train_seconds"})
        # The same, on the test rows whose target sentence never appears in the training split
        for qf, df in TASKS:
            t = f"{NAMES[qf]} -> {NAMES[df]}"
            idx = [i for i, k in enumerate(keys[df]) if k not in train_keys[df]]
            if not idx:
                continue
            for meth in (base, f"{base} fine-tuned on DODa train"):
                ranked = ranked_store.get((t, meth))
                if ranked is None:
                    continue
                m = evaluate(ranked[idx], [keys[df][i] for i in idx], keys[df])
                tracker.log(t + " (unseen targets)", meth, m, {"family": "dense", "subset": "unseen"})

    tracker.write(os.path.join(RESULTS, "retrieval_smoke.csv" if args.smoke else "retrieval.csv"))
    tracker.export_mlflow(os.path.join(RESULTS, "mlflow_runs_smoke.csv" if args.smoke else "mlflow_runs.csv"), experiment)
    with open(os.path.join(RESULTS, "stats_smoke.json" if args.smoke else "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


def run_embedder(tracker, ranked_store, name, model, prefixes, test, keys, params=None):
    qp, pp = prefixes
    cache = {}
    for qf, df in TASKS:
        task = f"{NAMES[qf]} -> {NAMES[df]}"
        t0 = time.time()
        if ("q", qf) not in cache:
            cache[("q", qf)] = encode(model, [r[qf] for r in test], qp)
        if ("p", df) not in cache:
            cache[("p", df)] = encode(model, [r[df] for r in test], pp)
        ranked = topk(cache[("q", qf)] @ cache[("p", df)].T, 100)
        m = evaluate(ranked, keys[df], keys[df])
        m["queries_per_second"] = len(test) / (time.time() - t0)
        tracker.log(task, name, m, {"family": "dense", **(params or {})})
        ranked_store[(task, name)] = ranked


def free(device):
    import gc
    gc.collect()
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()


def build_tiny_model(train):
    """A small random BERT with a word-level vocabulary, only for --smoke."""
    import tempfile
    import warnings
    warnings.filterwarnings("ignore")
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast
    d = tempfile.mkdtemp()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":"]
    seen = set(vocab)
    for r in train:
        for f in FIELDS:
            for w in r[f].lower().split():
                if w not in seen:
                    seen.add(w)
                    vocab.append(w)
    with open(os.path.join(d, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    BertTokenizerFast(os.path.join(d, "vocab.txt"), do_lower_case=True).save_pretrained(d)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=128, max_position_embeddings=64)).save_pretrained(d)
    word = models.Transformer(d, max_seq_length=32)
    return SentenceTransformer(modules=[word, models.Pooling(getattr(word, "get_embedding_dimension", None) and word.get_embedding_dimension() or word.get_word_embedding_dimension(), "mean")], device="cpu")


if __name__ == "__main__":
    main()
