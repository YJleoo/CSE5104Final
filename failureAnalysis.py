import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from dataLoadingPreprocessing import X, X_scaled, X_pca, X_umap, y

# name the cluster based on the most common activity in the cluster
def name_cluster(X):

    hierachical_model = AgglomerativeClustering(n_clusters=6).fit(X)
    cluster_name = pd.crosstab(hierachical_model.labels_, y).idxmax(axis=1)

    return pd.Series(hierachical_model.labels_).map(cluster_name)

pred_scaled = name_cluster(X_scaled)
pred_pca = name_cluster(X_pca)
pred_umap = name_cluster(X_umap)


# count the number of correct prediction in each cluster
results = pd.DataFrame({
    "standardized": (pred_scaled == y).groupby(y).mean(),
    "pca": (pred_pca == y).groupby(y).mean(),
    "umap": (pred_umap == y).groupby(y).mean(),
})
results["umap - pca"] = results["umap"] - results["pca"]

print("Correctly grouped for each category (k = 6, hierarchical)")
print(results.round(3))
print()


# Common mistakes
mistakes = pd.DataFrame({
    "actual": y[pred_umap != y],
    "predicted": pred_umap[pred_umap != y],
})
mistake_counts = mistakes.value_counts() 
print("Most common UMAP mistakes")
print(mistake_counts.head(5))
print()


# look at a row of mistake for each most common mistake pair
# tBodyAccMag-mean：how much the body is moving
# tGravityAcc-mean(): phone tilted

key_features = ["tBodyAccMag-mean()", "tGravityAcc-mean()-X", "tGravityAcc-mean()-Y", "tGravityAcc-mean()-Z"]

for actual, predicted in mistake_counts.index[:3]:
    row = y[(y == actual) & (pred_umap == predicted)].index[0]

    comparison = pd.DataFrame({
        "row " + str(row): X.loc[row, key_features],
        "avg actual (" + actual + ")": X[y == actual][key_features].mean(),
        "avg predicted (" + predicted + ")": X[y == predicted][key_features].mean(),
    })
    print("Row", row, "- actual:", actual, "- predicted:", predicted)
    print(comparison.round(3).to_string())
    print()
