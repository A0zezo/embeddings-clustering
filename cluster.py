"""Cluster short texts with TF-IDF + SVD embeddings and KMeans.

No external model API is used: the "embedding" is a truncated SVD of a TF-IDF
matrix, which is fast, runs offline, and is good enough to group short texts by
topic. Swap `embed()` for a sentence-transformer if you want dense embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


@dataclass
class Embedding:
    X: object          # sparse TF-IDF matrix
    Z: np.ndarray      # dense reduced vectors
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    explained: float   # share of TF-IDF variance kept


def embed(texts: list[str], n_components: int = 40, seed: int = 0) -> Embedding:
    if len(texts) < 3:
        raise ValueError("need at least 3 texts")
    vec = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1
    )
    X = vec.fit_transform(texts)
    upper = min(X.shape[0] - 1, X.shape[1] - 1)
    n = max(2, min(n_components, upper))
    svd = TruncatedSVD(n_components=n, random_state=seed)
    Z = svd.fit_transform(X)
    return Embedding(X, Z, vec, svd, float(svd.explained_variance_ratio_.sum()))


def choose_k(Z: np.ndarray, ks=range(2, 9), seed: int = 0) -> dict[int, float]:
    """Silhouette score per candidate k (higher is better)."""
    scores: dict[int, float] = {}
    for k in ks:
        if k >= Z.shape[0]:
            continue
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        if len(set(labels)) < 2:
            continue
        scores[int(k)] = float(silhouette_score(Z, labels))
    return scores


def cluster(Z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)


def top_terms(emb: Embedding, labels: np.ndarray, top: int = 5) -> dict[int, list[str]]:
    """Terms whose TF-IDF mass is most concentrated in one cluster."""
    terms = np.asarray(emb.vectorizer.get_feature_names_out())
    out: dict[int, list[str]] = {}
    for c in sorted(set(labels)):
        mask = labels == c
        mean_in = np.asarray(emb.X[mask].mean(axis=0)).ravel()
        mean_out = np.asarray(emb.X[~mask].mean(axis=0)).ravel() if (~mask).any() else 0.0
        lift = mean_in - mean_out
        order = np.argsort(lift)[::-1][:top]
        out[int(c)] = [terms[i] for i in order if lift[i] > 0]
    return out


def summarize(texts: list[str], labels: np.ndarray, top: int = 3) -> dict[int, dict]:
    """Per-cluster size plus a few representative (closest-to-centroid-free) items."""
    out: dict[int, dict] = {}
    for c in sorted(set(labels)):
        idx = np.where(labels == c)[0]
        out[int(c)] = {"size": int(len(idx)), "examples": [texts[i] for i in idx[:top]]}
    return out
