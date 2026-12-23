from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_@$]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """BM25 + TF-IDF cosine retriever combined with Reciprocal Rank Fusion."""

    def __init__(self, kb_path: str, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.kb_path = kb_path
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        raw = json.loads(Path(kb_path).read_text(encoding="utf-8"))
        self.docs: list[dict[str, Any]] = raw
        self._build_index()

    def _build_index(self) -> None:
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for doc in self.docs:
            text = f"{doc['title']} {doc['category']} {doc['keywords']} {doc['guidance']}"
            toks = tokenize(text)
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tf.append(tf)
            for term in tf:
                df[term] += 1

        n_docs = len(self.docs)
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / max(n_docs, 1)
        self._vocab = {term: idx for idx, term in enumerate(sorted(df))}
        self._bm25_idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self._tfidf_idf = np.zeros(len(self._vocab), dtype=np.float64)
        for term, idx in self._vocab.items():
            self._tfidf_idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float64)
        for i, tf in enumerate(self._doc_tf):
            for term, cnt in tf.items():
                idx = self._vocab[term]
                mat[i, idx] = (1.0 + math.log(cnt)) * self._tfidf_idf[idx]
            norm = np.linalg.norm(mat[i])
            if norm > 0.0:
                mat[i] /= norm
        self._tfidf_mat = mat

    def _bm25_scores(self, q_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs), dtype=np.float64)
        for i, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[i])
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avg_dl, 1e-9)))
            total = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._bm25_idf.get(term, 0.0)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            scores[i] = total
        return scores

    def _vec_scores(self, q_tokens: list[str]) -> np.ndarray:
        if not self._vocab:
            return np.zeros(len(self.docs), dtype=np.float64)
        q_tf = Counter(t for t in q_tokens if t in self._vocab)
        if not q_tf:
            return np.zeros(len(self.docs), dtype=np.float64)
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        for term, cnt in q_tf.items():
            idx = self._vocab[term]
            q_vec[idx] = (1.0 + math.log(cnt)) * self._tfidf_idf[idx]
        norm = np.linalg.norm(q_vec)
        if norm > 0.0:
            q_vec /= norm
        return self._tfidf_mat @ q_vec

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.docs:
            return []

        bm25 = self._bm25_scores(q_tokens)
        vec = self._vec_scores(q_tokens)

        bm25_order = np.argsort(-bm25)
        vec_order = np.argsort(-vec)

        bm25_rank = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        vec_rank = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(vec_order)}

        fused: list[tuple[float, int]] = []
        for idx in range(len(self.docs)):
            if bm25[idx] <= 0.0 and vec[idx] <= 0.0:
                continue
            score = (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + vec_rank[idx]))
            fused.append((score, idx))

        fused.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for rrf_score, idx in fused[:top_k]:
            doc = self.docs[idx]
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "guidance": doc["guidance"],
                    "bm25_score": round(float(bm25[idx]), 4),
                    "vec_score": round(float(vec[idx]), 4),
                    "rrf_score": round(float(rrf_score), 5),
                }
            )
        return results
