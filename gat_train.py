import os
import torch
import pandas as pd
import geopandas as gpd
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# -------------------------------
# Paths (portable structure)
# -------------------------------
BASE_DIR = os.path.dirname(__file__)

nodes_path = os.path.join(BASE_DIR, "..", "data", "S_GAT_Features_Filled.gpkg")
edges_csv_path = os.path.join(BASE_DIR, "..", "data", "Edges_Buildings_KNN_k4.csv")
embeddings_out_path = os.path.join(BASE_DIR, "..", "outputs", "embeddings", "S_Building_Embeddings.pt")

# -------------------------------
# Load nodes
# -------------------------------
nodes_gdf = gpd.read_file(nodes_path)

feature_cols = [c for c in nodes_gdf.columns if c not in ['B_ID', 'B_join_C', 'geometry', 'fid']]
x = torch.tensor(nodes_gdf[feature_cols].values, dtype=torch.float)

print(f"Node features shape: {x.shape}")

# -------------------------------
# Load edges
# -------------------------------
edges_df = pd.read_csv(edges_csv_path)

distances = edges_df['distance'].values
w_scaled = 1 - (distances - distances.min()) / (distances.max() - distances.min())
edges_df['weight_scaled'] = w_scaled

edge_index = torch.tensor(edges_df[['source', 'target']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df[['weight_scaled']].values, dtype=torch.float)

# -------------------------------
# GAT Model
# -------------------------------
class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=128, out_channels=64, heads=1, dropout=0.1):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = torch.relu(x)
        x = self.gat2(x, edge_index)
        return x

# -------------------------------
# Device setup (IMPORTANT FIX)
# -------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

x = x.to(device)
edge_index = edge_index.to(device)
edge_attr = edge_attr.to(device)

model = GAT(in_channels=x.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -------------------------------
# Training
# -------------------------------
epochs = 100

for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()

    z = model(x, edge_index)

    src, tgt = edge_index
    edge_weight = edge_attr[:, 0]

    pred = (z[src] * z[tgt]).sum(dim=1)
    loss = ((pred - 1) ** 2 * edge_weight).mean()

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}/{epochs} | Loss: {loss.item():.4f}")

# -------------------------------
# Save embeddings
# -------------------------------
os.makedirs(os.path.dirname(embeddings_out_path), exist_ok=True)
torch.save(z.detach().cpu(), embeddings_out_path)

print("✅ Embeddings saved successfully!")