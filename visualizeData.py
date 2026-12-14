from pathlib import Path
import matplotlib.pyplot as plt
from dataLoadingPreprocessing import X_pca, X_umap, pca, y

Path("figures").mkdir(exist_ok=True)

colors = {
    "WALKING": "#257de0",
    "WALKING_UPSTAIRS": "#f47230",
    "WALKING_DOWNSTAIRS": "#00b894",
    "SITTING": "#f2a600",
    "STANDING": "#ee7fac",
    "LAYING": "#008a17",
}

plt.figure(figsize=(8, 6))

plt.scatter(X_pca[:, 0], X_pca[:, 1], s=5, alpha=0.5, c=y.map(colors))

for activity in colors:
    plt.scatter([], [], s=20, color=colors[activity], label=activity)

plt.xlabel("PC1 (" + str(round(pca.explained_variance_ratio_[0] * 100, 1)) + "% of variance)")
plt.ylabel("PC2 (" + str(round(pca.explained_variance_ratio_[1] * 100, 1)) + "% of variance)")
plt.title("Data in the first 2 PCA components, colored by activity")
plt.legend()
plt.savefig("figures/data_pca.png")
plt.show()


# Same plot for UMAP
plt.figure(figsize=(8, 6))

plt.scatter(X_umap[:, 0], X_umap[:, 1], s=5, alpha=0.5, c=y.map(colors))

for activity in colors:
    plt.scatter([], [], s=20, color=colors[activity], label=activity)

plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("Data in UMAP (2 dimensions), colored by activity")
plt.legend()
plt.savefig("figures/data_umap.png")
plt.show()
