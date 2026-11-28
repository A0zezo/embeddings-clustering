"""Cluster a small support-ticket corpus and print what each cluster is about."""
import numpy as np

from cluster import choose_k, cluster, embed, summarize, top_terms
from corpus import TEXTS


def main():
    emb = embed(TEXTS, n_components=10, seed=0)
    print(f"texts={len(TEXTS)}  tfidf_features={emb.X.shape[1]}  svd_dims={emb.Z.shape[1]}  "
          f"variance_kept={emb.explained:.3f}")

    scores = choose_k(emb.Z, ks=range(2, 7))
    print("\nsilhouette by k")
    for k, s in scores.items():
        print(f"  k={k}  {s:.4f}")
    best_k = max(scores, key=scores.get)
    print(f"best k={best_k} ({scores[best_k]:.4f})")

    labels = cluster(emb.Z, best_k, seed=0)
    terms = top_terms(emb, labels, top=4)
    groups = summarize(TEXTS, labels, top=2)
    print()
    for c in sorted(groups):
        print(f"cluster {c}  n={groups[c]['size']}  top terms: {', '.join(terms[c])}")
        for ex in groups[c]["examples"]:
            print(f"    - {ex}")

    again = cluster(embed(TEXTS, n_components=10, seed=0).Z, best_k, seed=0)
    print(f"\nstable across reruns: {bool(np.array_equal(labels, again))}")


if __name__ == "__main__":
    main()
