import os
import torch
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score
)

from itertools import combinations

# -------------------------------
# Paths (portable)
# -------------------------------
BASE_DIR = os.path.dirname(__file__)

runs_dir = os.path.join(BASE_DIR, "..", "outputs", "embeddings", "runs")

# -------------------------------
# Load runs
# -------------------------------
files = [f for f in os.listdir(runs_dir) if f.endswith(".pt")]

all_labels = []
metrics = []

# -------------------------------
# Evaluate each run
# -------------------------------
for f in files:
    path = os.path.join(runs_dir, f)

    emb = torch.load(path)

    if isinstance(emb, torch.Tensor):
        emb = emb.detach().cpu().numpy()
    else:
        emb = np.array(emb)

    X = StandardScaler().fit_transform(emb)

    kmeans = KMeans(n_clusters=13, n_init=20, random_state=42)
    labels = kmeans.fit_predict(X)

    all_labels.append(labels)

    metrics.append([
        silhouette_score(X, labels),
        calinski_harabasz_score(X, labels),
        davies_bouldin_score(X, labels)
    ])

    print(f"{f} processed")

# -------------------------------
# Summary
# -------------------------------
metrics = np.array(metrics)

print("\n=== Stability Metrics ===")
print("Silhouette mean:", metrics[:, 0].mean())
print("CH mean:", metrics[:, 1].mean())
print("DB mean:", metrics[:, 2].mean())

# -------------------------------
# Pairwise ARI stability
# -------------------------------
aris = []

for a, b in combinations(all_labels, 2):
    aris.append(adjusted_rand_score(a, b))

print("\nMean Pairwise ARI:", np.mean(aris))