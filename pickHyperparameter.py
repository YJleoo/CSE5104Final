from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from dataLoadingPreprocessing import X_scaled, X_pca, X_umap

Path("figures").mkdir(exist_ok=True)

def pick_k(X, name):

    result = []

    for k in range(2, 11):

        kmeans_model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        hierachical_model = AgglomerativeClustering(n_clusters=k).fit(X)

        result.append({
            "k": k,
            "kmeans_silhouette": silhouette_score(X, kmeans_model.labels_),
            "hier_silhouette": silhouette_score(X, hierachical_model.labels_),
        })

    results = pd.DataFrame(result)
    print(name)
    print(results.round(3).to_string(index=False))

    # Silhouette plot
    plt.figure()
    plt.plot(results["k"], results["kmeans_silhouette"], label="k-means")
    plt.plot(results["k"], results["hier_silhouette"], label="hierarchical")
    plt.xlabel("k")
    plt.ylabel("silhouette score")
    plt.title("Silhouette score - " + name)
    plt.legend()
    plt.savefig("figures/silhouette_" + name + ".png")
    plt.show()

    return results


pick_k(X_scaled, "standardized")
pick_k(X_pca, "pca")
pick_k(X_umap, "umap")
