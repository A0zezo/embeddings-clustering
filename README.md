# embeddings-clustering

Group short texts (support tickets, reviews, feedback) into topics without any model API.
Texts are embedded with TF-IDF + truncated SVD, clustered with KMeans, and each cluster is
described by the terms that are most concentrated in it.

```
pip install -r requirements.txt
python demo.py
python -m pytest -q      # 5 passed in 0.85s
```

## How it works

1. `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` builds sparse vectors.
2. `TruncatedSVD` reduces them to a small dense matrix (the "embedding"). This is LSA, not a
   neural embedding: it is fast and offline, but it only captures literal term overlap.
   Swapping in `sentence-transformers` means replacing `embed()` and nothing else.
3. `KMeans(n_init=10)` for each candidate `k`; `choose_k()` reports the silhouette score so
   you pick `k` from data instead of guessing.
4. `top_terms()` ranks terms by `mean_tfidf_in_cluster - mean_tfidf_outside`, a cheap way to
   label a cluster.

## Real output (`python demo.py`)

```
texts=20  tfidf_features=107  svd_dims=10  variance_kept=0.562

silhouette by k
  k=2  0.1525
  k=3  0.1456
  k=4  0.3222
  k=5  0.3690
  k=6  0.4697
best k=6 (0.4697)

cluster 0  n=3  top terms: password, reset, reset password, password change
    - how do I reset my password
    - password reset link expired
cluster 1  n=4  top terms: subscription, cancel, plan, cancel subscription
    - how do I cancel my subscription
    - cancel plan before renewal date
cluster 2  n=7  top terms: app, upload, factor code, factor
    - two factor code not arriving
    - the app crashes when I open the camera
cluster 3  n=2  top terms: wrong, address, wrong address, package
    - invoice shows the wrong billing address
    - package delivered to the wrong address
cluster 4  n=2  top terms: refund, refund weeks, weeks, refund duplicate
    - refund for duplicate charge on my card
    - where is my refund it has been two weeks
cluster 5  n=2  top terms: order, twice order, twice, charged
    - charged twice for one order
    - order still says processing after five days

stable across reruns: True
```

Reading it: the 20 tickets split into password / subscription / refund / billing-address /
double-charge, plus one cluster that mixes app crashes, uploads and 2FA. Forcing `k=4` is worse
on this corpus, it puts 13 of the 20 texts in a single cluster, so the silhouette's `k=6` is the
better answer here. With a corpus of a few hundred texts the separation gets cleaner; 20
sentences is the floor for this to be meaningful.

## Limits

- Lexical embeddings only: "cannot log in" and "sign-in fails" land in different places unless
  they share words.
- KMeans assumes roughly spherical, similar-size clusters and needs `k` up front.
- In-memory only; there is no persistence layer.

## Files

| file | purpose |
| --- | --- |
| `cluster.py` | embed / choose_k / cluster / top_terms / summarize |
| `corpus.py` | 20 sample support tickets |
| `demo.py` | end-to-end run printed above |
| `tests/test_cluster.py` | shape, determinism, score range, cluster coverage |
