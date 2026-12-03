"""
Particle-verb compositionality prediction (English) - BERT + spaCy + scikit-learn + pandas.
One window, one "Upload file" button.

Pipeline:
  Raw text -> Normalization -> Cleaning -> Tokenization -> Lemmatization (spaCy)
           -> particle-verb detection (spaCy parser)
           -> BERT contextual embeddings (verb / particle / sentence)
           -> features (+ TF-IDF) -> Ridge regression (scikit-learn)
           -> compositionality score 0-5

Install once:
  pip install spacy transformers torch scikit-learn pandas scipy joblib openpyxl
  python -m spacy download en_core_web_md

Stop-words are NOT removed: the particles (up, out, off, down ...) are the information we need.
"""

# =============================================================================
# BLOC 1 - Imports
# =============================================================================
import csv
import html
import io
import json
import os
import queue
import re
import sys
import threading
import traceback
import unicodedata
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =============================================================================
# BLOC 2 - Settings
#   ALPHAS / BERT_WEIGHTS: tried automatically, the best pair is kept.
#   STRUCT_WEIGHT: weight of the small numeric block (structure + BERT similarities).
#   DEFAULT_TRAIN: if there is no saved model yet, the app trains once on this file
#                  (put en-pv-train.tsv in the same folder as this script).
# =============================================================================
SPACY_MODELS = ("en_core_web_md", "en_core_web_sm", "en_core_web_lg")
BERT_MODEL = "bert-base-uncased"
BERT_MAX_LEN = 256
ALPHAS = (10, 30, 100, 300)
BERT_WEIGHTS = (0.02, 0.05, 0.1)
STRUCT_WEIGHT = 0.15
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "pv_model_en.joblib")
DEFAULT_TRAIN = os.path.join(APP_DIR, "en-pv-train.tsv")

PARTICLES = {"up", "down", "out", "off", "on", "in", "over", "away", "back", "through",
             "apart", "around", "along", "forward", "aside", "across", "about", "by", "together"}

HELP_NLP = ("spaCy or its English model is missing. Install with:\n"
            "  pip install spacy\n  python -m spacy download en_core_web_md")
HELP_BERT = "BERT needs:\n  pip install torch transformers"


# =============================================================================
# BLOC 3 - Step 1: NORMALIZATION (text standardization, separate step)
# Fixes HTML entities, Unicode forms, curly quotes/dashes, invisible characters, URLs,
# detached contractions ("government 's" -> "government's", "do n't" -> "don't")
# and spaces around punctuation. Case and punctuation are kept (BERT likes them).
# =============================================================================
_QUOTES = {ord(c): "'" for c in "\u2018\u2019\u201a\u201b\u2032\u00b4`"}
_QUOTES.update({ord(c): '"' for c in "\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb"})
_QUOTES.update({ord(c): "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"})
_URL = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+\.\S+)", re.I)


def normalize_text(text):
    t = html.unescape(str(text))
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", t)
    t = t.translate(_QUOTES)
    t = _URL.sub(" ", t)
    t = re.sub(r'"{2,}', '"', t)
    t = re.sub(r"\s+(n't|'(?:s|re|ve|ll|d|m))(?=\W|$)", r"\1", t, flags=re.I)
    t = re.sub(r"\s+([,.;:!?%)\]])", r"\1", t)
    t = re.sub(r"([(\[$])\s+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


# =============================================================================
# BLOC 4 - Step 2: CLEANING (lower-case, no punctuation, single spaces)
# Same behaviour as the reference pipeline: "government 's" -> "government s"
# =============================================================================
def simple_clean(text):
    text = re.sub(r"[^\w\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


# =============================================================================
# BLOC 5 - Reading ANY file (the user never has to choose a format)
# Returns a list of dicts: text, id, pv, base, particle, score, plain.
# Understands: tables with any recognizable headers (tab / comma / semicolon / pipe),
# plain text (one sentence per line or whole paragraphs), JSON / JSONL, Excel, Word, PDF.
# Tables like en-pv-train.tsv are used fully (ContextID, ParticleVerb, scores...);
# anything else is just sentences and the particle verbs are found automatically.
# =============================================================================
def _norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


SENT_NAMES = {"context", "sentence", "sentences", "text", "example", "sent", "utterance",
              "line", "contextsentence", "snippet"}
ID_NAMES = {"contextid", "id", "sentenceid", "idx", "index"}
PV_NAMES = {"particleverb", "pv", "expression", "target", "mwe", "phrase", "phrasalverb",
            "targetexpression"}
BASE_NAMES = {"base", "verb", "baseverb", "lemma"}
PART_NAMES = {"particle", "prt"}
SCORE_NAMES = {"avg", "score", "rating", "mean", "gold", "compositionality", "label",
               "overall", "average"}
KNOWN_NAMES = SENT_NAMES | ID_NAMES | PV_NAMES | BASE_NAMES | PART_NAMES | SCORE_NAMES


def _to_float(v):
    """Number or None. Repairs numbers broken by Excel (1.090.910 -> 1.09091)."""
    v = str(v).strip()
    if re.fullmatch(r"\d\.\d{3}\.\d{3}", v):
        return float(v.replace(".", "")) / 1e6
    try:
        x = float(v.replace(",", ".") if re.fullmatch(r"\d+,\d+", v) else v)
        return x if np.isfinite(x) else None
    except ValueError:
        return None


def _item(text, **kw):
    d = {"text": str(text).strip(), "id": None, "pv": None, "base": None,
         "particle": None, "score": None, "plain": False}
    d.update(kw)
    return d


def table_to_items(df, headerless=False):
    cols = list(df.columns)
    names = {c: _norm(c) for c in cols}

    def pick(opts):
        for c in cols:
            if names[c] in opts:
                return c
        return None

    c_sent, c_id, c_pv = pick(SENT_NAMES), pick(ID_NAMES), pick(PV_NAMES)
    c_base, c_prt, c_score = pick(BASE_NAMES), pick(PART_NAMES), pick(SCORE_NAMES)
    if c_sent is None:
        others = [c for c in cols if c not in (c_id, c_pv, c_base, c_prt, c_score)] or cols
        c_sent = max(others, key=lambda c: df[c].astype(str).str.len().mean())
    if headerless:
        if all(re.fullmatch(r"\d+", str(v).strip()) for v in df[cols[0]]) and cols[0] != c_sent:
            c_id = cols[0]
        for c in cols:
            if c in (c_sent, c_id) or c_score is not None:
                continue
            vals = [_to_float(v) for v in df[c]]
            if all(v is not None and 0 <= v <= 5 for v in vals):
                c_score = c
    items = []
    for r in df.to_dict("records"):
        text = str(r.get(c_sent, "")).strip()
        if not text:
            continue
        pv = str(r.get(c_pv, "")).strip().lower() if c_pv else ""
        base = str(r.get(c_base, "")).strip().lower() if c_base else ""
        prt = str(r.get(c_prt, "")).strip().lower() if c_prt else ""
        if pv and not (base and prt):
            w = pv.split()
            if len(w) >= 2:
                base, prt = w[0], w[-1]
        if base and prt:
            pv = f"{base} {prt}"
        else:
            pv = base = prt = None
        items.append(_item(text, id=(str(r[c_id]).strip() if c_id and str(r[c_id]).strip() else None),
                           pv=pv, base=base, particle=prt,
                           score=_to_float(r[c_score]) if c_score else None))
    return items


def _split_line(line, d):
    return line.split("\t") if d == "\t" else next(csv.reader([line], delimiter=d))


def _try_table(lines):
    for d in ("\t", ";", "|", ","):
        try:
            hdr = [h.strip() for h in _split_line(lines[0], d)]
        except Exception:
            continue
        if len(hdr) >= 2 and any(_norm(h) in KNOWN_NAMES for h in hdr):
            si = next((i for i, h in enumerate(hdr) if _norm(h) in SENT_NAMES), None)
            rows = []
            for line in lines[1:]:
                cells = _split_line(line, d)
                extra = len(cells) - len(hdr)
                if extra > 0 and si is not None:  # delimiter inside the sentence
                    cells = cells[:si] + [d.join(cells[si:si + extra + 1])] + cells[si + extra + 1:]
                cells = (cells + [""] * len(hdr))[:len(hdr)]
                rows.append(cells)
            return pd.DataFrame(rows, columns=hdr, dtype=str), False
    sample = lines[:30]
    counts = {len(l.split("\t")) for l in sample}
    if len(counts) == 1 and counts.pop() >= 2:  # headerless table, tab separated
        rows = [l.split("\t") for l in lines]
        return pd.DataFrame(rows, columns=[f"c{i}" for i in range(len(rows[0]))], dtype=str), True
    return None, False


def _text_to_items(text):
    lines = [l.rstrip("\r") for l in text.split("\n") if l.strip()]
    if not lines:
        return []
    df, headerless = _try_table(lines)
    if df is not None:
        return table_to_items(df, headerless)
    if _norm(lines[0]) in SENT_NAMES:
        lines = lines[1:]
    return [_item(l, plain=True) for l in lines if l.strip()]


def _decode(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw[:4096]:
        raise ValueError("Could not read this file.")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1", errors="replace")


def _docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", " ", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _json_items(text):
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = [json.loads(l) for l in text.splitlines() if l.strip()]
        except ValueError:
            return None
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    if not isinstance(data, list) or not data:
        return None
    if all(isinstance(x, str) for x in data):
        return [_item(x, plain=True) for x in data if x.strip()]
    if all(isinstance(x, dict) for x in data):
        return table_to_items(pd.DataFrame(data).fillna("").astype(str))
    return None


def read_any_file(path):
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.strip():
        raise ValueError("The file is empty.")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        if "word/document.xml" in names:
            items = _text_to_items(_docx_text(path))
        elif any(n.startswith("xl/") for n in names):
            items = table_to_items(pd.read_excel(path, dtype=str).fillna(""))
        else:
            raise ValueError("Could not read this file.")
    elif raw[:5] == b"%PDF-":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ValueError("Could not read this file (PDF support needs: pip install pypdf).")
        items = _text_to_items("\n".join((p.extract_text() or "") for p in PdfReader(path).pages))
    else:
        text = _decode(raw)
        items = _json_items(text) if text.lstrip()[:1] in ("[", "{") else None
        if items is None:
            items = _text_to_items(text)
    if not items:
        raise ValueError("No sentences found in this file.")
    return items


# =============================================================================
# BLOC 6 - spaCy: load the model, split paragraphs, find particle verbs
# Tokenization + lemmatization + dependency parser. A particle verb is a verb with a
# child labelled "prt" (e.g. "crack" + "down"), plus an adjacent listed particle.
# =============================================================================
def load_nlp():
    try:
        import spacy
    except ImportError:
        return None, None
    for name in SPACY_MODELS:
        try:
            return spacy.load(name, disable=["ner"]), name
        except Exception:
            continue
    return None, None


def split_plain_items(items, nlp):
    """Paragraph lines are split into sentences; table rows are left untouched."""
    out = []
    plain = [it for it in items if it["plain"]]
    parts = {}
    if plain:
        try:
            for it, doc in zip(plain, nlp.pipe([it["text"] for it in plain], batch_size=64)):
                parts[id(it)] = [s.text.strip() for s in doc.sents if s.text.strip()]
        except Exception:
            parts = {id(it): [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", it["text"]) if p.strip()]
                     for it in plain}
    for it in items:
        if it["plain"]:
            out.extend(_item(p, plain=True) for p in parts.get(id(it), [it["text"]]))
        else:
            out.append(it)
    return out


def _find_pair(toks, lem, b, p):
    """Closest (verb, particle) positions for a GIVEN base verb and particle."""
    vi = [i for i, t in enumerate(toks) if lem[i] == b or t.lower_ == b]
    pi = [i for i, t in enumerate(toks) if t.lower_ == p]
    best = None
    for v in vi:
        for q in pi:
            if 0 < q - v <= 8 and (best is None or q - v < best[1] - best[0]):
                best = (v, q)
    return best


def detect_particle_verbs(toks):
    """Particle verbs found automatically in a sentence (any sentence, no labels needed)."""
    pos = {t.i: k for k, t in enumerate(toks)}
    found = []
    for k, t in enumerate(toks):
        h = pos.get(t.head.i)
        if h is None or h >= k or k - h > 8 or t.head.pos_ not in ("VERB", "AUX"):
            continue
        if (t.dep_ == "prt" or t.tag_ == "RP"
                or (t.dep_ == "advmod" and t.lower_ in PARTICLES and k - h == 1)):
            if (h, k) not in found:
                found.append((h, k))
    # fallback when the parser attached the particle elsewhere: tagger label RP (particle)
    # right after a verb, e.g. "pull your leggings up" / "wind up"
    if not found:
        for k, t in enumerate(toks):
            if t.tag_ == "RP" or (t.lower_ in PARTICLES and t.pos_ in ("ADP", "ADV", "PART")):
                for h in range(k - 1, max(k - 5, -1), -1):
                    if toks[h].pos_ == "VERB":
                        if t.tag_ == "RP" or k - h == 1:
                            found.append((h, k))
                        break
    return found


# =============================================================================
# BLOC 7 - Sentence preparation (pandas-friendly rows)
# For every sentence: normalization -> spaCy -> lemmas -> particle verb(s) -> positions
# and a few structural numbers (found, gap between verb and particle, adjacent,
# parser label "prt", verb inflected, sentence length).
# Several particle verbs in one sentence give several rows.
# =============================================================================
def prepare_rows(items, nlp, progress=None):
    if nlp is None:
        raise RuntimeError(HELP_NLP)
    items = split_plain_items(items, nlp)
    norm = [normalize_text(it["text"]) for it in items]
    total = len(items)
    rows = []
    for n, (it, nt, doc) in enumerate(zip(items, norm, nlp.pipe(norm, batch_size=64)), 1):
        toks = [t for t in doc if not t.is_space]
        lem = [t.lemma_.lower() for t in toks]
        lemma_txt = " ".join(l for l, t in zip(lem, toks) if not t.is_punct)
        if it["pv"]:
            pairs = [(it["base"], it["particle"], _find_pair(toks, lem, it["base"], it["particle"]))]
        else:
            pairs = [(lem[v], toks[q].lower_, (v, q)) for v, q in detect_particle_verbs(toks)]
        common = {"text": it["text"], "norm": nt, "id": it["id"], "gold": it["score"],
                  "lemma_txt": lemma_txt}
        if not pairs:
            rows.append({**common, "pv": None, "base": None, "particle": None, "found": 0,
                         "vspan": None, "pspan": None, "struct": [0] * 6})
        for b, p, pair in pairs:
            if pair:
                v, q = pair
                gap = q - v - 1
                struct = [1, gap, int(gap == 0), int(toks[q].dep_ == "prt"),
                          int(toks[v].lower_ != b), len(toks)]
                vspan = (toks[v].idx, toks[v].idx + len(toks[v].text))
                pspan = (toks[q].idx, toks[q].idx + len(toks[q].text))
            else:
                struct, vspan, pspan = [0, -1, 0, 0, 0, len(toks)], None, None
            rows.append({**common, "pv": f"{b} {p}", "base": b, "particle": p,
                         "found": int(pair is not None), "vspan": vspan, "pspan": pspan,
                         "struct": struct})
        if progress and n % 50 == 0:
            progress(n, total)
    return rows


# =============================================================================
# BLOC 8 - BERT contextual embeddings (frozen BERT, no fine-tuning)
# For each sentence we take the vector of the verb and of the particle IN CONTEXT
# (mean of the word-pieces, average of the last 4 layers) and the sentence vector.
# We also embed the verb, the particle and the whole phrase ALONE.
# Compositionality idea: if the verb in context is still close to the verb alone,
# the meaning is literal (compositional); if not, it is idiomatic.
# =============================================================================
def _cos(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n else 0.0


class BertEncoder:
    def __init__(self, name=BERT_MODEL):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(HELP_BERT) from e
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, output_hidden_states=True).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.dim = self.model.config.hidden_size
        self.cache = {}

    def encode(self, texts, spans, batch_size=16, progress=None):
        """texts: list[str]; spans: per text a list of (start, end) character spans.
        Returns sentence vectors (n, dim) and, per text, one vector for each span."""
        n, d = len(texts), self.dim
        sent = np.zeros((n, d), dtype=np.float32)
        span_out = [[np.zeros(d, dtype=np.float32) for _ in s] for s in spans]
        order = np.argsort([len(t) for t in texts])
        for b in range(0, n, batch_size):
            idx = order[b:b + batch_size]
            enc = self.tok([texts[i] for i in idx], return_offsets_mapping=True, truncation=True,
                           max_length=BERT_MAX_LEN, padding=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").numpy()
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.no_grad():
                hs = self.model(**enc).hidden_states
            h = self.torch.stack(hs[-4:]).mean(0).cpu().numpy()
            for j, i in enumerate(idx):
                off = offs[j]
                real = off[:, 1] > off[:, 0]  # drops [CLS] [SEP] and padding
                if real.any():
                    sent[i] = h[j][real].mean(0)
                for k, (s, e) in enumerate(spans[i]):
                    m = real & (off[:, 0] < e) & (off[:, 1] > s)
                    if m.any():
                        span_out[i][k] = h[j][m].mean(0)
            if progress:
                progress(min(b + batch_size, n), n)
        return sent, span_out

    def static(self, words):
        """Vectors of words / phrases embedded alone (cached)."""
        new = [w for w in words if w not in self.cache]
        if new:
            _, sv = self.encode(new, [[(0, len(w))] for w in new])
            for w, v in zip(new, sv):
                self.cache[w] = v[0]
        return {w: self.cache[w] for w in words}


# =============================================================================
# BLOC 9 - Feature table (pandas + numpy)
#   small block  = 6 structural numbers + 8 BERT similarities (cosines)
#   big block    = BERT vectors [verb in context | particle in context | sentence]
# =============================================================================
class Feats:
    def __init__(self, df, small, big):
        self.df, self.small, self.big = df, small, big

    def take(self, idx):
        return Feats(self.df.iloc[idx], self.small[idx], self.big[idx])


def build_features(rows, enc, progress=None):
    texts = [r["norm"] for r in rows]
    spans = [[r["vspan"], r["pspan"]] if r["found"] else [] for r in rows]
    sent, spv = enc.encode(texts, spans, progress=progress)
    words = sorted({r["base"] for r in rows} | {r["particle"] for r in rows} | {r["pv"] for r in rows})
    stat = enc.static(words)
    zero = np.zeros(enc.dim, dtype=np.float32)
    small, big = [], []
    for i, r in enumerate(rows):
        vc, pc = (spv[i][0], spv[i][1]) if r["found"] else (zero, zero)
        vs, ps, pvs = stat[r["base"]], stat[r["particle"]], stat[r["pv"]]
        span = (vc + pc) / 2
        sims = [_cos(vc, vs), _cos(pc, ps), _cos(vc, pc), _cos(vc, sent[i]), _cos(pc, sent[i]),
                _cos(vs, ps), _cos(span, pvs), _cos(vc, pvs)]
        small.append(list(r["struct"]) + sims)
        big.append(np.concatenate([vc, pc, sent[i]]))
    df = pd.DataFrame({
        "ParticleVerb": [r["pv"] for r in rows], "Base": [r["base"] for r in rows],
        "Particle": [r["particle"] for r in rows], "lemma_txt": [r["lemma_txt"] for r in rows],
        "Avg": [np.nan if r["gold"] is None else r["gold"] for r in rows]})
    return Feats(df, np.array(small, dtype=float), np.array(big, dtype=float))


# =============================================================================
# BLOC 10 - scikit-learn: vectorization + Ridge regression
#   TF-IDF (characters of the expression), one-hot (verb, particle), TF-IDF (lemmatized
#   sentence), standardized numbers and BERT vectors -> one big matrix -> Ridge.
#   alpha = how cautious the model is, bw = weight of the BERT vectors.
# =============================================================================
def _blocks(parts, F, bw):
    tv, oh, tc, ss_small, ss_big = parts
    return sp.hstack([
        tv.transform(F.df["ParticleVerb"]),
        oh.transform(F.df[["Base", "Particle"]]),
        tc.transform(F.df["lemma_txt"]) * 2,
        sp.csr_matrix(ss_small.transform(F.small) * STRUCT_WEIGHT),
        sp.csr_matrix(ss_big.transform(F.big) * bw),
    ]).tocsr()


def fit_model(F, y, alpha, bw):
    parts = (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(F.df["ParticleVerb"]),
             OneHotEncoder(handle_unknown="ignore").fit(F.df[["Base", "Particle"]]),
             TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000).fit(F.df["lemma_txt"]),
             StandardScaler().fit(F.small), StandardScaler().fit(F.big))
    return parts, Ridge(alpha=alpha).fit(_blocks(parts, F, bw), y), bw


def predict_model(model, F):
    parts, ridge, bw = model
    return np.clip(ridge.predict(_blocks(parts, F, bw)), 0, 5)


def _metrics(pred, y):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    rho = float(spearmanr(pred, y)[0]) if len(y) > 2 and np.ptp(y) > 0 and np.ptp(pred) > 0 else None
    return rho, float(np.sqrt(np.mean((pred - y) ** 2)))


# =============================================================================
# BLOC 11 - Cross-validation (scikit-learn + scipy)
# Expressions are split in 5 groups: train on 4, test on the 5th, so a particle verb is
# never in both parts (new expressions in the test set, as in the shared task).
# Spearman (official metric) and RMSE are computed for every (alpha, BERT weight).
# =============================================================================
def evaluate(F, folds=5, progress=None):
    y = F.df["Avg"].values
    groups = F.df["ParticleVerb"].values
    folds = max(2, min(folds, len(set(groups))))
    grid = [(a, w) for a in ALPHAS for w in BERT_WEIGHTS]
    results, done = [], 0
    for alpha, bw in grid:
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=folds).split(F.df, y, groups):
            pred[te] = predict_model(fit_model(F.take(tr), y[tr], alpha, bw), F.take(te))
            done += 1
            if progress:
                progress(done, len(grid) * folds)
        rho, rmse = _metrics(pred, y)
        results.append((alpha, bw, rho if rho is not None else -1.0, rmse))
    base_rmse = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    best = max(results, key=lambda r: r[2])
    return results, base_rmse, (best[0], best[1])


# =============================================================================
# BLOC 12 - The report: every sentence, step by step
# Raw text -> Normalization -> Cleaning -> Tokenization -> Lemmatization
#          -> particle verb -> compositionality score
# =============================================================================
def processing_report(rows, nlp, header):
    cleaned = [simple_clean(r["norm"]) for r in rows]
    docs = nlp.pipe(cleaned, batch_size=64)
    total = len(rows)
    out = list(header) + ["=" * 70, ""]
    for n, (r, clean, doc) in enumerate(zip(rows, cleaned, docs), 1):
        head = f"[{n}/{total}]"
        if r["id"]:
            head += f" ContextID {r['id']}"
        if r["pv"]:
            head += f" | {r['pv']}"
        toks = [t for t in doc if not t.is_space]
        out += [head,
                "Raw text:        " + r["text"],
                "Normalization:   " + r["norm"],
                "Cleaning:        " + clean,
                "Tokenization:    " + " | ".join(t.text for t in toks),
                "Lemmatization:   " + " ".join(t.lemma_ for t in toks)]
        if r["pv"]:
            line = f"Particle verb:   {r['pv']}"
            if not r["found"]:
                line += "  (position not found in the sentence)"
            out.append(line)
            if r.get("pred") is not None:
                line = f"Compositionality: {r['pred']:.2f} / 5"
                if r["gold"] is not None:
                    line += f"   (human: {r['gold']:.2f})"
                out.append(line)
        else:
            out.append("Particle verb:   none found in this sentence")
        out.append("")
    return "\n".join(out)


# =============================================================================
# BLOC 13 - Engine: connects everything (used by the window and by the command line)
# =============================================================================
class Engine:
    def __init__(self, log=print, progress=lambda f: None):
        self.log, self.progress = log, progress
        self.nlp = self.nlp_name = self.bert = self.model = None

    def _cb(self, lo, hi):
        return lambda n, t: self.progress(lo + (hi - lo) * n / max(t, 1))

    def get_nlp(self):
        if self.nlp is None:
            self.log("Loading spaCy model...")
            self.nlp, self.nlp_name = load_nlp()
            if self.nlp is None:
                raise RuntimeError(HELP_NLP)
        return self.nlp

    def get_bert(self):
        if self.bert is None:
            self.log(f"Loading BERT ({BERT_MODEL}) - the first time it is downloaded...")
            self.bert = BertEncoder()
        return self.bert

    def _featurize(self, items, lo, hi):
        nlp = self.get_nlp()
        self.log("Normalizing, tokenizing, lemmatizing and finding particle verbs...")
        rows = prepare_rows(items, nlp, self._cb(lo, lo + (hi - lo) * 0.3))
        idx = [i for i, r in enumerate(rows) if r["pv"]]
        if not idx:
            raise ValueError(
                f"{len(rows)} sentences were read, but no particle verb was found "
                f"(spaCy model: {self.nlp_name}).\n\n"
                "If your file has a column with the particle verbs (e.g. ParticleVerb or "
                "Base + Particle), its header was not recognized. Otherwise the sentences "
                "contain no verb + particle that spaCy can detect.\n"
                "First sentence read: " + (rows[0]["text"][:120] if rows else "-"))
        enc = self.get_bert()
        self.log("Computing BERT embeddings...")
        F = build_features([rows[i] for i in idx], enc, self._cb(lo + (hi - lo) * 0.3, hi))
        return rows, idx, F

    def _fit_on(self, F, lo, hi):
        lab = [i for i, g in enumerate(F.df["Avg"]) if not np.isnan(g)]
        if len(lab) < 30:
            raise ValueError("At least 30 sentences with human scores are needed to train.")
        Fl = F.take(lab)
        self.log("Validating on unseen expressions (this takes a while)...")
        results, base_rmse, (alpha, bw) = evaluate(Fl, progress=self._cb(lo, hi - 0.05))
        self.log("Training the final model...")
        model = fit_model(Fl, Fl.df["Avg"].values, alpha, bw)
        self.model = {"model": model, "bert": BERT_MODEL, "n": len(lab)}
        import joblib
        joblib.dump(self.model, MODEL_PATH)
        best = max(results, key=lambda r: r[2])
        return [f"Validation (unseen expressions): Spearman={best[2]:.3f}  RMSE={best[3]:.3f}"
                f"  (always guessing the mean: RMSE={base_rmse:.3f})",
                f"Chosen: alpha={alpha}, BERT weight={bw}. Model saved: {os.path.basename(MODEL_PATH)}"]

    def ensure_model(self):
        if self.model is not None:
            return
        if os.path.exists(MODEL_PATH):
            import joblib
            self.model = joblib.load(MODEL_PATH)
            return
        if os.path.exists(DEFAULT_TRAIN):
            self.log("First start: training once on en-pv-train.tsv...")
            _, _, F = self._featurize(read_any_file(DEFAULT_TRAIN), 0.02, 0.3)
            self._fit_on(F, 0.3, 0.7)
            return
        raise ValueError("There is no trained model yet. Upload a file that contains human "
                         "scores first, and choose to train with it.")

    def run(self, items, train=False, source="file"):
        rows, idx, F = self._featurize(items, 0.02, 0.4)
        notes = []
        if train:
            notes = self._fit_on(F, 0.4, 0.85)
        else:
            self.ensure_model()
        self.progress(0.88)
        self.log("Predicting compositionality scores...")
        preds = predict_model(self.model["model"], F)
        for i, p in zip(idx, preds):
            rows[i]["pred"] = float(p)
        gold = [(rows[i]["gold"], rows[i]["pred"]) for i in idx if rows[i]["gold"] is not None]
        if len(gold) > 2:
            rho, rmse = _metrics([g[1] for g in gold], [g[0] for g in gold])
            tag = " (measured on the training data, so optimistic)" if train else ""
            notes.append("Comparison with the human scores: Spearman="
                         + (f"{rho:.3f}" if rho is not None else "n/a") + f"  RMSE={rmse:.3f}" + tag)
        header = [f"Compositionality prediction - {source}",
                  f"{len(rows)} sentences/rows, {len(idx)} particle verbs scored (0 = idiomatic, 5 = literal)",
                  f"Model: {BERT_MODEL} + Ridge (scikit-learn) | spaCy: {self.nlp_name}"] + notes
        self.log("Building the report...")
        report = processing_report(rows, self.get_nlp(), header)
        self.progress(1.0)
        return {"report": report, "rows": rows, "source": source}


def save_results(result, path):
    """Full results table (.tsv). If every row has a unique ContextID, also writes the
    shared-task files en-pv-pred.tsv (no header) and submission.zip in the same folder."""
    rows = result["rows"]
    df = pd.DataFrame({
        "ContextID": [r["id"] or "" for r in rows], "ParticleVerb": [r["pv"] or "" for r in rows],
        "Score": [f"{r['pred']:.4f}" if r.get("pred") is not None else "" for r in rows],
        "HumanScore": ["" if r["gold"] is None else f"{r['gold']:.4f}" for r in rows],
        "Sentence": [r["text"] for r in rows]})
    df.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
    scored = [r for r in rows if r.get("pred") is not None]
    ids = [r["id"] for r in scored]
    msg = f"Saved: {path}"
    if scored and all(ids) and len(set(ids)) == len(ids):
        folder = os.path.dirname(path)
        tsv = os.path.join(folder, "en-pv-pred.tsv")
        with open(tsv, "w", encoding="utf-8", newline="") as f:
            for r in scored:
                f.write(f"{r['id']}\t{r['pred']:.4f}\n")
        with zipfile.ZipFile(os.path.join(folder, "submission.zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.write(tsv, arcname="en-pv-pred.tsv")
        msg += " (+ en-pv-pred.tsv and submission.zip)"
    return msg


# =============================================================================
# BLOC 14 - Window (tkinter): ONE "Upload file" button
# Heavy work runs in a background thread so the window never freezes.
# If the uploaded file contains human scores, the app asks once: train with it, or only
# predict and compare. Otherwise it simply predicts with the trained model.
# =============================================================================
def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    q = queue.Queue()
    engine = Engine(log=lambda m: q.put(("status", m)), progress=lambda f: q.put(("progress", f)))
    state = {"result": None, "busy": False}
    root = tk.Tk()
    root.title("Particle-verb compositionality (English, BERT)")
    root.geometry("1000x760")
    status = tk.StringVar(value="Click \"Upload file\" and choose your file.")

    def show(text):
        output.configure(state="normal")
        output.delete("1.0", tk.END)
        output.insert("1.0", text)
        output.configure(state="disabled")

    def poll():
        try:
            while True:
                kind, *a = q.get_nowait()
                if kind == "status":
                    status.set(a[0])
                elif kind == "progress":
                    bar["value"] = a[0] * 100
                elif kind == "done":
                    state["result"], state["busy"] = a[0], False
                    show(a[0]["report"])
                    bar["value"] = 100
                    status.set(f"Done: {a[0]['source']}")
                    upload_btn.configure(state="normal")
                elif kind == "error":
                    state["busy"] = False
                    bar["value"] = 0
                    upload_btn.configure(state="normal")
                    status.set("Something went wrong.")
                    messagebox.showerror("Something went wrong", a[0])
        except queue.Empty:
            pass
        root.after(100, poll)

    def upload():
        if state["busy"]:
            return
        path = filedialog.askopenfilename(title="Choose a file")
        if not path:
            return
        try:
            items = read_any_file(path)
        except Exception as e:
            messagebox.showerror("Something went wrong", str(e))
            return
        train = False
        if any(it["score"] is not None for it in items):
            ans = messagebox.askyesnocancel(
                "This file has human scores",
                "Yes  = train the model with this file (and validate it)\n"
                "No   = only predict and compare with the human scores\nCancel = stop")
            if ans is None:
                return
            train = ans
        state["busy"] = True
        upload_btn.configure(state="disabled")
        bar["value"] = 0
        status.set("Working...")

        def work():
            try:
                q.put(("done", engine.run(items, train=train, source=os.path.basename(path))))
            except Exception as e:
                traceback.print_exc()
                q.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()

    def save():
        if not state["result"]:
            messagebox.showinfo("Nothing to save", "Upload a file first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".tsv", initialfile="results_en.tsv")
        if path:
            try:
                status.set(save_results(state["result"], path))
            except Exception as e:
                messagebox.showerror("Something went wrong", str(e))

    def clear():
        if not state["busy"]:
            state["result"] = None
            show("")
            bar["value"] = 0
            status.set("Cleared.")

    top = tk.Frame(root)
    top.pack(fill="x", padx=12, pady=10)
    upload_btn = tk.Button(top, text="Upload file", command=upload, font=("Segoe UI", 12, "bold"), width=18)
    upload_btn.pack(side="left")
    tk.Button(top, text="Save results", command=save, font=("Segoe UI", 10)).pack(side="left", padx=8)
    tk.Button(top, text="Clear", command=clear, font=("Segoe UI", 10)).pack(side="left")
    bar = ttk.Progressbar(root, maximum=100)
    bar.pack(fill="x", padx=12)
    output = scrolledtext.ScrolledText(root, font=("Consolas", 10), wrap="word", state="disabled")
    output.pack(fill="both", expand=True, padx=12, pady=8)
    tk.Label(root, textvariable=status, anchor="w").pack(fill="x", padx=12, pady=(0, 8))
    poll()
    root.mainloop()


def cli(argv):
    """python compositionality_app.py input_file [results.tsv]"""
    eng = Engine(log=lambda m: print(m, file=sys.stderr))
    result = eng.run(read_any_file(argv[1]), source=os.path.basename(argv[1]))
    if len(argv) > 2:
        print(save_results(result, argv[2]))
    else:
        print(result["report"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli(sys.argv)
    else:
        main()
