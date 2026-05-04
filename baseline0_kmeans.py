import os
import torch
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score
)

# -------------------------------
# Paths (portable)
# -------------------------------
BASE_DIR = os.path.dirname(__file__)

embeddings_path = os.path.join(
    BASE_DIR, "..", "outputs", "embeddings", "S_Building_Embeddings.pt"
)

fullmodel_csv = os.path.join(
    BASE_DIR, "..", "data", "GAT_Cluster_Labels.csv"
)

# -------------------------------
# Load embeddings
# -------------------------------
embeddings = torch.load(embeddings_path)

# convert to numpy safely
if isinstance(embeddings, torch.Tensor):
    embeddings = embeddings.detach().cpu().numpy()
else:
    embeddings = np.array(embeddings)

print(f"Embeddings shape: {embeddings.shape}")

# -------------------------------
# Standardization
# -------------------------------
X_scaled = StandardScaler().fit_transform(embeddings)

# -------------------------------
# KMeans clustering
# -------------------------------
k = 13
kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
labels = kmeans.fit_predict(X_scaled)

# -------------------------------
# Metrics
# -------------------------------
sil = silhouette_score(X_scaled, labels)
ch = calinski_harabasz_score(X_scaled, labels)
db = davies_bouldin_score(X_scaled, labels)

print("\nBaseline1 metrics:")
print("Silhouette:", sil)
print("Calinski-Harabasz:", ch)
print("Davies-Bouldin:", db)

# -------------------------------
# ARI vs Full model
# -------------------------------
df_full = pd.read_csv(fullmodel_csv)

ari = adjusted_rand_score(df_full[f'k{k}'], labels)

print("\nARI:", ari)