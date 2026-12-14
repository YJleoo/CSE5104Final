# HAR Clustering

Unsupervised clustering (k-means and hierarchical) of the UCI HAR dataset. The activity labels are only used to evaluate the clusters.

## Setup

```bash
pip install -r requirements.txt
```

Extract the dataset so that its files are in `data/UCI HAR Dataset/`.

## Commands

Run all of the commands from this folder, because the figures are saved to `figures/`.

| Command | Action |
|---|---|
| `python dataLoadingPreprocessing.py` | Loads the dataset, standardizes it, runs PCA and UMAP, and prints the dataset size and PCA variance |
| `python visualizeData.py` | Plots the dataset in 2D with PCA and with UMAP, colored by activity |
| `python pickHyperparameter.py` | Prints and plots the silhouette scores of k-means and hierarchical clustering for k = 2 to 10 |
| `python evaluation.py` | Runs k-means and hierarchical clustering, prints the adjusted Rand index (ARI), normalized mutual information (NMI) and run times, and plots the scores |
| `python failureAnalysis.py` | Prints the share of each activity grouped correctly (hierarchical, k = 6) and the most common mistakes on the UMAP data |

The other scripts import `dataLoadingPreprocessing.py`, so each run loads the data and runs PCA and UMAP again.

## File Breakdown

| Part | Script | Output |
|---|---|---|
| Load, standardize, PCA, UMAP | `dataLoadingPreprocessing.py` | printed |
| Visualize data | `visualizeData.py` | `figures/data_pca.png`, `figures/data_umap.png` |
| Pick k (silhouette) | `pickHyperparameter.py` | `figures/silhouette_standardized.png`, `figures/silhouette_pca.png`, `figures/silhouette_umap.png` |
| Cluster and evaluate | `evaluation.py` | `figures/scores.png` |
| Failure analysis | `failureAnalysis.py` | printed |
