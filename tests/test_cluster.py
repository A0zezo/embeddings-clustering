import numpy as np

from cluster import choose_k, cluster, embed, summarize, top_terms
from corpus import TEXTS


def test_embed_shapes():
    emb = embed(TEXTS, n_components=10)
    assert emb.Z.shape[0] == len(TEXTS)
    assert emb.Z.shape[1] == 10
    assert 0.0 < emb.explained <= 1.0


def test_too_few_texts():
    try:
        embed(["a", "b"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_choose_k_scores_in_range():
    emb = embed(TEXTS, n_components=10)
    scores = choose_k(emb.Z, ks=range(2, 6))
    assert scores, "no scores produced"
    assert all(-1.0 <= s <= 1.0 for s in scores.values())


def test_cluster_is_deterministic():
    emb = embed(TEXTS, n_components=10)
    a = cluster(emb.Z, 4, seed=7)
    b = cluster(emb.Z, 4, seed=7)
    assert np.array_equal(a, b)


def test_top_terms_and_summary_cover_all_clusters():
    emb = embed(TEXTS, n_components=10)
    labels = cluster(emb.Z, 4)
    terms = top_terms(emb, labels)
    summ = summarize(TEXTS, labels)
    assert set(terms) == set(summ) == set(labels.tolist())
    assert sum(v["size"] for v in summ.values()) == len(TEXTS)
    assert all(len(v) <= 5 for v in terms.values())
