# Urban Morphology Representation using Graph Attention Networks (GAT)

## Overview
This project presents a computational framework for urban morphological analysis using Graph Attention Networks (GAT) and unsupervised clustering methods. The goal is to learn meaningful spatial embeddings of urban building structures and evaluate clustering performance and stability.

The framework integrates:
- Graph-based representation of building footprints
- GAT-based embedding learning
- K-Means clustering baselines
- Stability analysis across multiple runs

---

## Project Structure

Marib_GAT_Project/

├── src/
│   ├── gat_train.py
│   ├── baseline0_kmeans.py
│   ├── baseline1_kmeans.py
│   └── cluster_stability.py
│
├── data/
│   └── (input datasets)
│
├── outputs/
│   ├── embeddings/
│   └── clustering/
│
├── requirements.txt
└── README.md

---

## Methodology

### 1. Graph Construction
Buildings are represented as nodes in a spatial graph. Edges are constructed using K-Nearest Neighbors (KNN), with weights derived from normalized Euclidean distances.

### 2. GAT Embedding Learning
A Graph Attention Network (GAT) is trained in an unsupervised manner to generate low-dimensional embeddings that capture spatial relationships.

### 3. Baseline Models
Two baseline methods are implemented:
- Baseline 0: K-Means clustering on engineered spatial features
- Baseline 1: K-Means clustering on GAT embeddings

### 4. Stability Analysis
Multiple embedding runs are evaluated using clustering stability metrics:
- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Adjusted Rand Index (ARI)

---

## Technologies Used
- Python 3.11
- PyTorch
- PyTorch Geometric
- GeoPandas
- Scikit-learn
- Pandas
- NumPy

---

## Installation

Install dependencies using:

pip install -r requirements.txt

---

## Usage

### Step 1: Train GAT model
python src/gat_train.py

### Step 2: Run Baseline 0 (Feature-based clustering)
python src/baseline0_kmeans.py

### Step 3: Run Baseline 1 (Embedding-based clustering)
python src/baseline1_kmeans.py

### Step 4: Run Stability Analysis
python src/cluster_stability.py

---

## Outputs

The pipeline generates:
- Node embeddings
- Cluster labels
- Evaluation metrics (Silhouette, CH, DB)
- Stability analysis results (ARI across runs)

---

## Reproducibility

All experiments are designed to be fully reproducible using:
- Fixed random seeds
- Relative file paths (os.path.join)
- Standardized preprocessing pipeline

Note: Input datasets are not included due to size and contextual constraints. However, all results can be reproduced by running the provided scripts.

---

## Notes

- The project is designed for research and academic purposes.
- It supports scalable analysis of urban morphology using graph-based machine learning.

---

## License

This project is intended for academic and research use only.

---

## Contact

For questions or collaboration inquiries, please contact the corresponding author.