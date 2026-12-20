import json
import re
from urllib.parse import quote
import numpy as np
from hazm import Normalizer, word_tokenize, stopwords_list
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


def load_corpus(path: str) -> list[dict]:
    """Load corpus.json. Each record keeps id, title, abstract and label."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for rec in data:
        title = (rec.get("title") or "").strip()
        abstract = (rec.get("abstract") or "").strip()
        if not title and not abstract:
            continue
        records.append({
            "id": rec.get("id"),
            "title": title,
            "abstract": abstract,
            "label": rec.get("label"),      # broad subject area (noisy); used for evaluation
        })
    return records


_normalizer = Normalizer()
_stopwords = set(stopwords_list())

_CHAR_MAP = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه"})

_PUNCT = re.compile(r"[^\w\s\u200c]", flags=re.UNICODE)


def preprocess(text: str) -> str:
    if not text:
        return ""
    text = text.translate(_CHAR_MAP)
    text = _normalizer.normalize(text)
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _stopwords and len(t) > 1]
    return " ".join(tokens)


def prepare_texts(records: list[dict]) -> list[str]:
    return [preprocess(r["title"] + " " + r["abstract"]) for r in records]


def build_index(clean_texts: list[str], ngram_range=(1, 2), min_df=2):
    model = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    matrix = model.fit_transform(clean_texts)
    return model, matrix


def build_bm25_index(clean_texts: list[str]):
    tokenized_corpus = [text.split() for text in clean_texts]
    return BM25Okapi(tokenized_corpus)


def vectorize_query(query: str, model):
    clean_query = preprocess(query)
    if not clean_query:
        return None
    return model.transform([clean_query])


def score(query_vec, matrix) -> np.ndarray:
    return cosine_similarity(query_vec, matrix).ravel()




def tfidf_scores(clean_query: str, model, matrix) -> np.ndarray:
    if not clean_query:
        return np.zeros(matrix.shape[0])
    return score(model.transform([clean_query]), matrix)


def bm25_scores(clean_query: str, bm25_model) -> np.ndarray:
    if not clean_query:
        return np.zeros(len(bm25_model.doc_len))
    return np.asarray(bm25_model.get_scores(clean_query.split()))


def rank(scores: np.ndarray, k: int) -> list[int]:
    k = max(0, min(k, len(scores)))
    top = np.argsort(-scores)[:k]
    return [int(i) for i in top if scores[i] > 0]


def make_sid_link(title: str, max_words: int = 10) -> str:
    short = re.sub(r"[()]", " ", title)
    short = " ".join(short.split()[:max_words])
    return "https://sid.ir/search/paper/" + quote(short, safe="") + "/fa"


def format_output(top_idx: list[int], scores: np.ndarray, records: list[dict]) -> list[dict]:
    results = []
    for i in top_idx:
        rec = records[i]
        results.append({
            "id": rec["id"],
            "title": rec["title"],
            "label": rec.get("label"),
            "score": round(float(scores[i]), 4),
            "link": make_sid_link(rec["title"]),
        })
    return results


def recommend(query: str, k: int, model, matrix, records: list[dict]) -> list[dict]:
    query_vec = vectorize_query(query, model)
    if query_vec is None:
        return []
    scores = score(query_vec, matrix)
    top_idx = rank(scores, k)
    return format_output(top_idx, scores, records)


def recommend_bm25(query: str, k: int, bm25_model, records: list[dict]) -> list[dict]:
    clean_query = preprocess(query)
    if not clean_query:
        return []
    scores = bm25_scores(clean_query, bm25_model)
    top_idx = rank(scores, k)
    return format_output(top_idx, scores, records)
