import time
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from dataLoadingPreprocessing import X_scaled, X_pca, X_umap, y, y_moving, pca_seconds, umap_seconds

results = []

def evaluate(X, k, name, labels, labels_name):

    start = time.time()
    kmeans_model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    kmeans_seconds = time.time() - start

    start = time.time()
    hierachical_model = AgglomerativeClustering(n_clusters=k).fit(X)
    hierachical_seconds = time.time() - start

    # Kmeans
    results.append({
        "setup": name,
        "method": "k-means",
        "k": k,
        "labels": labels_name,
        "ARI": adjusted_rand_score(labels, kmeans_model.labels_),
        "NMI": normalized_mutual_info_score(labels, kmeans_model.labels_),
        "seconds": kmeans_seconds,
    })

    # Hierarchical
    results.append({
        "setup": name,
        "method": "hierarchical",
        "k": k,
        "labels": labels_name,
        "ARI": adjusted_rand_score(labels, hierachical_model.labels_),
        "NMI": normalized_mutual_info_score(labels, hierachical_model.labels_),
        "seconds": hierachical_seconds,
    })


# k chosen from the silhouette plots
# We noticed that there is a potential split between moving and non-moving activity
evaluate(X_scaled, 2, "standardized", y_moving, "moving/still")
evaluate(X_pca, 2, "pca", y_moving, "moving/still")
evaluate(X_umap, 3, "umap", y_moving, "moving/still")

# k = 6, scored against the 6 activities
evaluate(X_scaled, 6, "standardized", y, "6 activities")
evaluate(X_pca, 6, "pca", y, "6 activities")
evaluate(X_umap, 6, "umap", y, "6 activities")

print(pd.DataFrame(results).round(3).to_string(index=False))
print()
print("PCA took", round(pca_seconds, 2), "seconds")
print("UMAP took", round(umap_seconds, 2), "seconds")

# Score comparison graph
scores = pd.DataFrame(results)
scores["name"] = scores["setup"] + "\n" + scores["method"]

fig, axes = plt.subplots(2, 1, figsize=(8, 6))

titles = {
    "moving/still": "Scored against moving vs still (k from silhouette: 2, 2, 3)",
    "6 activities": "Scored against the 6 activities (k = 6)",
}

for ax, labels_name in zip(axes, titles):
    group = scores[scores["labels"] == labels_name]
    x = range(len(group))
    ari_bars = ax.bar([i - 0.2 for i in x], group["ARI"], width=0.4, label="ARI")
    nmi_bars = ax.bar([i + 0.2 for i in x], group["NMI"], width=0.4, label="NMI")
    ax.bar_label(ari_bars, fmt="%.2f", fontsize=8)
    ax.bar_label(nmi_bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, group["name"])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("score")
    ax.set_title(titles[labels_name])
    ax.legend(ncol=2)

plt.tight_layout()
plt.savefig("figures/scores.png")
plt.show()
