# HAR Clustering

Unsupervised clustering of UCI HAR dataset using k-means and hierarchical clustering algorithms. Activity labels are used only to assess clustering performance.

## Setup

```bash
pip install -r requirements.txt
```

Extract files from the dataset to `data/UCI HAR Dataset/`.

## Commands

All commands are to be run from this folder. Figures are saved to `figures/`.

| Command | Action |
|---|---|
| `python dataLoadingPreprocessing.py` | Load dataset, standardize, apply PCA and UMAP, print size of dataset and variance explained by PCA |
| `python visualizeData.py` | Create 2D plot of the dataset using PCA and UMAP; color the points using activity label |
| `python pickHyperparameter.py` | Calculate and plot Silhouette scores of k-means and hierarchical clustering for k in [2,10] |
| `python evaluation.py` | Run clustering with k-means and hierarchical clustering, print ARI, NMI, and run time; also plot scores |
| `python failureAnalysis.py` | Output classification success rate of activities (using hierarchical clustering with k=6) as well as the most common errors, on UMAP space |

The other scripts import `dataLoadingPreprocessing.py`, so each run loads the data and runs PCA and UMAP again.

## File Breakdown

| Part | Script | Output |
|---|---|---|
| Load, standardize, PCA, UMAP | `dataLoadingPreprocessing.py` | printed |
| Visualize data | `visualizeData.py` | `figures/data_pca.png`, `figures/data_umap.png` |
| Pick k (silhouette) | `pickHyperparameter.py` | `figures/silhouette_standardized.png`, `figures/silhouette_pca.png`, `figures/silhouette_umap.png` |
| Cluster and evaluate | `evaluation.py` | `figures/scores.png` |
| Failure analysis | `failureAnalysis.py` | printed |
