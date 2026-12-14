import time
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from umap import UMAP

# Dataset
DATASET = Path(__file__).parent / "data" / "UCI HAR Dataset"
features = pd.read_csv(DATASET / "features.txt", sep=r"\s+", header=None)[1]
features = features + features.groupby(features).cumcount().map(lambda c: f"_{c}" if c else "")

# Target categories
activities = pd.read_csv(DATASET / "activity_labels.txt", sep=r"\s+", header=None, index_col=0)[1]


# Load data
X_train = pd.read_csv(DATASET / "train" / "X_train.txt", sep=r"\s+", header=None, names=features)
X_test = pd.read_csv(DATASET / "test" / "X_test.txt", sep=r"\s+", header=None, names=features)
X = pd.concat([X_train, X_test], ignore_index=True)

y_train = pd.read_csv(DATASET / "train" / "y_train.txt", header=None)[0]
y_test = pd.read_csv(DATASET / "test" / "y_test.txt", header=None)[0]
y = pd.concat([y_train, y_test], ignore_index=True).map(activities)


# Show the first 5 rows of the data
print("Data size:", X.shape[0], "rows,", X.shape[1], "features")
print(X.head())
print(y.head())
print()


# Moving vs still (the 3 walking activities are moving, the rest are still)
moving = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"]
y_moving = y.isin(moving).map({True: "MOVING", False: "STILL"})


# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# PCA
start = time.time()
pca = PCA(n_components=0.90)
X_pca = pca.fit_transform(X_scaled)
pca_seconds = time.time() - start

# PCA result
pca_results = pd.DataFrame({
    "component": range(1, pca.n_components_ + 1),
    "variance": pca.explained_variance_ratio_,
})
print(pca_results.round(3).to_string(index=False))
print()


# UMAP
start = time.time()
umap = UMAP(random_state=42)
X_umap = umap.fit_transform(X_scaled)
umap_seconds = time.time() - start
